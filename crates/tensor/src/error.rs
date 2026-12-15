use std::fmt;

/// Errors returned by tensor construction and operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TensorError {
    ShapeMismatch {
        expected: usize,
        actual: usize,
    },
    InvalidAxis {
        axis: usize,
        ndim: usize,
    },
    InvalidShape(String),
    BroadcastError {
        lhs: Vec<usize>,
        rhs: Vec<usize>,
    },
    MatmulIncompatible {
        lhs: Vec<usize>,
        rhs: Vec<usize>,
    },
    InvalidReshape {
        from_numel: usize,
        to_shape: Vec<usize>,
    },
    EmptyInput(&'static str),
}

impl fmt::Display for TensorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ShapeMismatch { expected, actual } => {
                write!(
                    f,
                    "data length mismatch: expected {expected} elements, got {actual}"
                )
            }
            Self::InvalidAxis { axis, ndim } => {
                write!(f, "axis {axis} out of bounds for tensor with ndim {ndim}")
            }
            Self::InvalidShape(msg) => write!(f, "invalid shape: {msg}"),
            Self::BroadcastError { lhs, rhs } => {
                write!(f, "cannot broadcast shapes {lhs:?} and {rhs:?}")
            }
            Self::MatmulIncompatible { lhs, rhs } => {
                write!(f, "incompatible matmul shapes {lhs:?} and {rhs:?}")
            }
            Self::InvalidReshape {
                from_numel,
                to_shape,
            } => {
                write!(
                    f,
                    "cannot reshape tensor with {from_numel} elements to {to_shape:?}"
                )
            }
            Self::EmptyInput(ctx) => write!(f, "empty input in {ctx}"),
        }
    }
}

impl std::error::Error for TensorError {}
