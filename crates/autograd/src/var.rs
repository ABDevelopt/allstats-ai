use allstats_tensor::Tensor;
use std::cell::{Cell, RefCell};
use std::collections::HashSet;
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};

static NEXT_NODE_ID: AtomicUsize = AtomicUsize::new(1);

thread_local! {
    static NO_GRAD_DEPTH: Cell<usize> = const { Cell::new(0) };
}

pub fn is_grad_enabled() -> bool {
    NO_GRAD_DEPTH.with(|d| d.get() == 0)
}

/// Runs `f` with autograd graph construction temporarily disabled.
pub fn no_grad<F, R>(f: F) -> R
where
    F: FnOnce() -> R,
{
    struct Guard;
    impl Drop for Guard {
        fn drop(&mut self) {
            NO_GRAD_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
        }
    }
    NO_GRAD_DEPTH.with(|d| d.set(d.get() + 1));
    let _guard = Guard;
    f()
}

pub(crate) type BackwardFn = Box<dyn Fn(&Tensor) -> Vec<Tensor>>;

pub(crate) struct Node {
    pub id: usize,
    pub data: Tensor,
    pub grad: Option<Tensor>,
    pub requires_grad: bool,
    pub parents: Vec<Var>,
    pub backward_fn: Option<BackwardFn>,
}

/// Differentiable tensor variable backed by a dynamic computational graph.
// shortcut: single-threaded Rc<RefCell<Node>>, upgrade to Arc/tape arena when adding Rayon/Burn backend
#[derive(Clone)]
pub struct Var(pub(crate) Rc<RefCell<Node>>);

impl std::fmt::Debug for Var {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let n = self.0.borrow();
        f.debug_struct("Var")
            .field("id", &n.id)
            .field("shape", &n.data.shape)
            .field("requires_grad", &n.requires_grad)
            .finish()
    }
}

impl Var {
    /// Creates a leaf constant variable (`requires_grad = false`).
    pub fn constant(data: Tensor) -> Self {
        Self(Rc::new(RefCell::new(Node {
            id: NEXT_NODE_ID.fetch_add(1, Ordering::Relaxed),
            data,
            grad: None,
            requires_grad: false,
            parents: Vec::new(),
            backward_fn: None,
        })))
    }

    /// Creates a trainable parameter variable (`requires_grad = true`).
    pub fn param(data: Tensor) -> Self {
        Self(Rc::new(RefCell::new(Node {
            id: NEXT_NODE_ID.fetch_add(1, Ordering::Relaxed),
            data,
            grad: None,
            requires_grad: true,
            parents: Vec::new(),
            backward_fn: None,
        })))
    }

    /// Creates a variable with explicit `requires_grad`.
    pub fn new(data: Tensor, requires_grad: bool) -> Self {
        if requires_grad {
            Self::param(data)
        } else {
            Self::constant(data)
        }
    }

    pub(crate) fn from_op(data: Tensor, parents: Vec<Var>, backward_fn: BackwardFn) -> Self {
        let any_requires_grad = is_grad_enabled() && parents.iter().any(|p| p.requires_grad());
        if !any_requires_grad {
            return Self::constant(data);
        }
        Self(Rc::new(RefCell::new(Node {
            id: NEXT_NODE_ID.fetch_add(1, Ordering::Relaxed),
            data,
            grad: None,
            requires_grad: true,
            parents,
            backward_fn: Some(backward_fn),
        })))
    }

    pub fn id(&self) -> usize {
        self.0.borrow().id
    }

    pub fn requires_grad(&self) -> bool {
        self.0.borrow().requires_grad
    }

    pub fn shape(&self) -> Vec<usize> {
        self.0.borrow().data.shape.clone()
    }

    pub fn ndim(&self) -> usize {
        self.0.borrow().data.ndim()
    }

    pub fn numel(&self) -> usize {
        self.0.borrow().data.numel()
    }

    pub fn data(&self) -> Tensor {
        self.0.borrow().data.clone()
    }

    pub fn set_data(&self, new_data: Tensor) {
        let mut node = self.0.borrow_mut();
        assert_eq!(
            node.data.shape, new_data.shape,
            "set_data shape mismatch: expected {:?}, got {:?}",
            node.data.shape, new_data.shape
        );
        node.data = new_data;
    }

    pub fn grad(&self) -> Option<Tensor> {
        self.0.borrow().grad.clone()
    }

    pub fn zero_grad(&self) {
        self.0.borrow_mut().grad = None;
    }

    /// Scales the stored gradient tensor in-place (used by gradient clipping).
    pub fn scale_grad(&self, factor: f32) {
        if let Some(ref mut g) = self.0.borrow_mut().grad {
            for v in &mut g.data {
                *v *= factor;
            }
        }
    }

    /// Mutates the underlying tensor data in-place (used by optimizers).
    pub fn with_data_mut<F: FnOnce(&mut Tensor)>(&self, f: F) {
        let mut node = self.0.borrow_mut();
        f(&mut node.data);
    }

    /// Detaches from graph history as a leaf constant.
    pub fn detach(&self) -> Self {
        Self::constant(self.data())
    }

    /// Runs reverse-mode automatic differentiation from this scalar variable.
    pub fn backward(&self) {
        let root_shape = self.shape();
        let root_numel: usize = root_shape.iter().copied().product::<usize>().max(1);
        assert_eq!(
            root_numel, 1,
            "backward() must be called on a scalar (1-element) tensor, got shape {root_shape:?}"
        );

        let mut topo: Vec<Var> = Vec::new();
        let mut visited: HashSet<usize> = HashSet::new();
        build_topo(self, &mut visited, &mut topo);

        {
            let mut root = self.0.borrow_mut();
            let init_grad = Tensor::ones(root.data.shape.clone());
            accumulate_into(&mut root.grad, &init_grad);
        }

        for var in topo.into_iter().rev() {
            let (grad_opt, has_fn, parents) = {
                let n = var.0.borrow();
                (n.grad.clone(), n.backward_fn.is_some(), n.parents.clone())
            };
            let Some(upstream) = grad_opt else {
                continue;
            };
            if !has_fn {
                continue;
            }
            let grads = {
                let n = var.0.borrow();
                let bfn = n.backward_fn.as_ref().expect("checked");
                bfn(&upstream)
            };
            assert_eq!(
                grads.len(),
                parents.len(),
                "backward_fn returned mismatched parent gradient count"
            );
            for (parent, g) in parents.into_iter().zip(grads) {
                if parent.requires_grad() {
                    let mut p = parent.0.borrow_mut();
                    accumulate_into(&mut p.grad, &g);
                }
            }
        }
    }
}

fn build_topo(v: &Var, visited: &mut HashSet<usize>, topo: &mut Vec<Var>) {
    let id = v.id();
    if !visited.insert(id) {
        return;
    }
    let parents = v.0.borrow().parents.clone();
    for p in &parents {
        build_topo(p, visited, topo);
    }
    topo.push(v.clone());
}

fn accumulate_into(slot: &mut Option<Tensor>, contrib: &Tensor) {
    match slot {
        Some(existing) => {
            *existing = existing
                .add(contrib)
                .expect("gradient shape mismatch during accumulation");
        }
        None => {
            *slot = Some(contrib.clone());
        }
    }
}

/// Reduces a broadcasted gradient back down to `target_shape`.
pub fn unbroadcast(grad: &Tensor, target_shape: &[usize]) -> Tensor {
    if grad.shape == target_shape {
        return grad.clone();
    }
    if target_shape.is_empty() {
        return grad.sum_all();
    }

    let mut cur = grad.clone();
    while cur.ndim() > target_shape.len() {
        cur = cur.sum_axis(0, false).expect("sum extra leading dim");
    }
    for (axis, &dim) in target_shape.iter().enumerate() {
        if dim == 1 && cur.shape[axis] > 1 {
            cur = cur.sum_axis(axis, true).expect("sum broadcasted axis");
        }
    }
    if cur.shape != target_shape {
        cur = cur
            .reshape(target_shape.to_vec())
            .expect("reshape unbroadcast");
    }
    cur
}
