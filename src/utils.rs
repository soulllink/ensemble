use rand::Rng;
use serde::{Deserialize, Serialize};

pub type Matrix = Vec<Vec<f64>>;

pub fn generate_ternary_weights(rows: usize, cols: usize) -> Matrix {
    let mut rng = rand::thread_rng();
    let mut weights = vec![vec![0.0; cols]; rows];
    for i in 0..rows {
        for j in 0..cols {
            let rand: f64 = rng.gen();
            // Continuous latent weights initialization
            weights[i][j] = (rand - 0.5) * 2.0; 
        }
    }
    weights
}

pub fn quantize(weights: &Matrix) -> Matrix {
    let rows = weights.len();
    let cols = if rows > 0 { weights[0].len() } else { 0 };
    let mut q_weights = vec![vec![0.0; cols]; rows];
    for i in 0..rows {
        for j in 0..cols {
            let w = weights[i][j];
            if w > 0.33 {
                q_weights[i][j] = 1.0;
            } else if w < -0.33 {
                q_weights[i][j] = -1.0;
            } else {
                q_weights[i][j] = 0.0;
            }
        }
    }
    q_weights
}

pub fn mat_mul(a: &Matrix, b: &Matrix) -> Matrix {
    let a_rows = a.len();
    let a_cols = a[0].len();
    let b_cols = b[0].len();
    let mut result = vec![vec![0.0; b_cols]; a_rows];

    for i in 0..a_rows {
        for j in 0..b_cols {
            let mut sum = 0.0;
            for k in 0..a_cols {
                sum += a[i][k] * b[k][j];
            }
            result[i][j] = sum;
        }
    }
    result
}

pub fn transpose(a: &Matrix) -> Matrix {
    let rows = a.len();
    if rows == 0 { return vec![]; }
    let cols = a[0].len();
    let mut result = vec![vec![0.0; rows]; cols];
    for i in 0..rows {
        for j in 0..cols {
            result[j][i] = a[i][j];
        }
    }
    result
}

pub fn softmax(a: &Matrix) -> Matrix {
    a.iter()
        .map(|row| {
            let max_val = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let exps: Vec<f64> = row.iter().map(|&val| (val - max_val).exp()).collect();
            let sum_exp: f64 = exps.iter().sum();
            exps.into_iter().map(|val| val / sum_exp).collect()
        })
        .collect()
}

pub fn softmax_backward(grad_output: &Matrix, softmax_output: &Matrix) -> Matrix {
    let rows = grad_output.len();
    let cols = grad_output[0].len();
    let mut grad_input = vec![vec![0.0; cols]; rows];
    for i in 0..rows {
        for j in 0..cols {
            let s_j = softmax_output[i][j];
            let mut sum = 0.0;
            for k in 0..cols {
                let s_k = softmax_output[i][k];
                if j == k {
                    sum += grad_output[i][k] * s_j * (1.0 - s_j);
                } else {
                    sum -= grad_output[i][k] * s_j * s_k;
                }
            }
            grad_input[i][j] = sum;
        }
    }
    grad_input
}

pub fn average_probabilities(probs_a: &Matrix, probs_b: &Matrix) -> Matrix {
    probs_a.iter().zip(probs_b.iter()).map(|(row_a, row_b)| {
        row_a.iter().zip(row_b.iter()).map(|(val_a, val_b)| (val_a + val_b) / 2.0).collect()
    }).collect()
}

pub fn calculate_cross_entropy(predicted_probs: &Matrix, target_indices: &[usize]) -> f64 {
    let mut loss = 0.0;
    for i in 0..predicted_probs.len() {
        let target_idx = target_indices[i];
        let prob = predicted_probs[i].get(target_idx).copied().unwrap_or(0.0);
        loss -= (prob + 1e-9).ln();
    }
    loss / predicted_probs.len() as f64
}

// Compute dL/dLogits for cross entropy loss
pub fn cross_entropy_backward(predicted_probs: &Matrix, target_indices: &[usize]) -> Matrix {
    let rows = predicted_probs.len();
    let cols = predicted_probs[0].len();
    let mut grad = vec![vec![0.0; cols]; rows];
    let n = rows as f64;
    for i in 0..rows {
        for j in 0..cols {
            if j == target_indices[i] {
                grad[i][j] = (predicted_probs[i][j] - 1.0) / n;
            } else {
                grad[i][j] = predicted_probs[i][j] / n;
            }
        }
    }
    grad
}

pub fn mat_add(a: &Matrix, b: &Matrix) -> Matrix {
    let mut result = a.clone();
    for i in 0..result.len() {
        for j in 0..result[i].len() {
            result[i][j] += b[i][j];
        }
    }
    result
}

pub fn mat_sub(a: &Matrix, b: &Matrix) -> Matrix {
    let mut result = a.clone();
    for i in 0..result.len() {
        for j in 0..result[i].len() {
            result[i][j] -= b[i][j];
        }
    }
    result
}

pub fn sample_top_k(probs: &[f64], k: usize, temperature: f64) -> usize {
    let mut rng = rand::thread_rng();
    let mut adjusted_probs: Vec<f64> = probs.iter()
        .map(|&p| ((p + 1e-9).ln() / temperature).exp())
        .collect();
    
    let sum: f64 = adjusted_probs.iter().sum();
    for p in &mut adjusted_probs {
        *p /= sum;
    }

    let mut indices: Vec<usize> = (0..adjusted_probs.len()).collect();
    indices.sort_by(|&a, &b| adjusted_probs[b].partial_cmp(&adjusted_probs[a]).unwrap_or(std::cmp::Ordering::Equal));
    
    let k = k.min(indices.len());
    let top_k_indices = &indices[0..k];
    
    let mut top_k_probs: Vec<f64> = top_k_indices.iter().map(|&i| adjusted_probs[i]).collect();
    let top_k_sum: f64 = top_k_probs.iter().sum();
    for p in &mut top_k_probs {
        *p /= top_k_sum;
    }

    let mut rand_val: f64 = rng.gen();
    for (i, &p) in top_k_probs.iter().enumerate() {
        if rand_val < p {
            return top_k_indices[i];
        }
        rand_val -= p;
    }
    
    *top_k_indices.last().unwrap()
}