use rand::Rng;
use serde::{Deserialize, Serialize};
use crate::utils::{generate_ternary_weights, quantize, mat_mul, transpose, softmax, softmax_backward, Matrix};

#[derive(Serialize, Deserialize, Clone)]
pub struct BitLinear {
    pub latent_weights: Matrix,
    #[serde(skip)]
    pub weights: Matrix,
}

impl BitLinear {
    pub fn new(in_features: usize, out_features: usize) -> Self {
        Self {
            latent_weights: generate_ternary_weights(in_features, out_features),
            weights: vec![],
        }
    }

    pub fn forward(&mut self, input: &Matrix) -> Matrix {
        self.weights = quantize(&self.latent_weights);
        mat_mul(input, &self.weights)
    }

    pub fn backward(&mut self, input: &Matrix, grad_output: &Matrix, lr: f64) -> Matrix {
        let input_t = transpose(input);
        let grad_w = mat_mul(&input_t, grad_output);
        
        let w_t = transpose(&self.weights);
        let grad_input = mat_mul(grad_output, &w_t);
        
        for i in 0..self.latent_weights.len() {
            for j in 0..self.latent_weights[i].len() {
                self.latent_weights[i][j] -= lr * grad_w[i][j];
            }
        }
        
        grad_input
    }

    pub fn resize(&mut self, new_in: usize, new_out: usize) {
        let current_in = self.latent_weights.len();
        let current_out = if current_in > 0 { self.latent_weights[0].len() } else { 0 };
        let mut rng = rand::thread_rng();

        if new_in > current_in {
            for _ in current_in..new_in {
                let mut new_row = vec![0.0; current_out];
                for j in 0..current_out {
                    new_row[j] = (rng.gen::<f64>() - 0.5) * 2.0;
                }
                self.latent_weights.push(new_row);
            }
        }

        let actual_in = self.latent_weights.len();
        if new_out > current_out {
            for i in 0..actual_in {
                for _ in current_out..new_out {
                    self.latent_weights[i].push((rng.gen::<f64>() - 0.5) * 2.0);
                }
            }
        }
    }
}

#[derive(Serialize, Deserialize, Clone)]
pub struct BitDiTBlock {
    pub qkv_layer: BitLinear,
    pub output_layer: BitLinear,
    pub mlp1: BitLinear,
    pub mlp2: BitLinear,

    #[serde(skip)] x_cache: Matrix,
    #[serde(skip)] q_cache: Matrix,
    #[serde(skip)] k_cache: Matrix,
    #[serde(skip)] v_cache: Matrix,
    #[serde(skip)] attn_cache: Matrix,
    #[serde(skip)] context_cache: Matrix,
    #[serde(skip)] hidden_cache: Matrix,
    #[serde(skip)] mlp1_cache: Matrix,
    #[serde(skip)] mlp1_act_cache: Matrix,
}

impl BitDiTBlock {
    pub fn new(embed_dim: usize) -> Self {
        Self {
            qkv_layer: BitLinear::new(embed_dim, embed_dim * 3),
            output_layer: BitLinear::new(embed_dim, embed_dim),
            mlp1: BitLinear::new(embed_dim, embed_dim * 4),
            mlp2: BitLinear::new(embed_dim * 4, embed_dim),
            x_cache: vec![],
            q_cache: vec![],
            k_cache: vec![],
            v_cache: vec![],
            attn_cache: vec![],
            context_cache: vec![],
            hidden_cache: vec![],
            mlp1_cache: vec![],
            mlp1_act_cache: vec![],
        }
    }

    pub fn forward(&mut self, x: &Matrix) -> Matrix {
        self.x_cache = x.clone();
        let embed_dim = x[0].len();

        let qkv = self.qkv_layer.forward(x);
        self.q_cache = qkv.iter().map(|row| row[0..embed_dim].to_vec()).collect();
        self.k_cache = qkv.iter().map(|row| row[embed_dim..embed_dim * 2].to_vec()).collect();
        self.v_cache = qkv.iter().map(|row| row[embed_dim * 2..embed_dim * 3].to_vec()).collect();

        let k_t = transpose(&self.k_cache);
        let mut scores = mat_mul(&self.q_cache, &k_t);

        let scale = (embed_dim as f64).sqrt();
        for row in &mut scores {
            for val in row {
                *val /= scale;
            }
        }

        self.attn_cache = softmax(&scores);
        self.context_cache = mat_mul(&self.attn_cache, &self.v_cache);
        
        let attention_out = self.output_layer.forward(&self.context_cache);

        let mut hidden = vec![vec![0.0; embed_dim]; x.len()];
        for i in 0..x.len() {
            for j in 0..embed_dim {
                hidden[i][j] = x[i][j] + attention_out[i][j];
            }
        }
        self.hidden_cache = hidden.clone();

        self.mlp1_cache = self.mlp1.forward(&hidden);
        
        self.mlp1_act_cache = self.mlp1_cache.clone();
        for row in &mut self.mlp1_act_cache {
            for val in row {
                *val = val.max(0.0); // ReLU
            }
        }
        
        let mlp2_out = self.mlp2.forward(&self.mlp1_act_cache);

        let mut output = vec![vec![0.0; embed_dim]; x.len()];
        for i in 0..x.len() {
            for j in 0..embed_dim {
                output[i][j] = hidden[i][j] + mlp2_out[i][j];
            }
        }
        output
    }

    pub fn backward(&mut self, grad_output: &Matrix, lr: f64) -> Matrix {
        let embed_dim = self.x_cache[0].len();
        
        // Final residual: out = hidden + mlp2_out
        // grad_hidden = grad_output + grad_from_mlp
        // grad_mlp2_out = grad_output
        let grad_mlp2_out = grad_output.clone();
        
        let grad_mlp1_act = self.mlp2.backward(&self.mlp1_act_cache, &grad_mlp2_out, lr);
        
        // ReLU backward
        let mut grad_mlp1 = grad_mlp1_act.clone();
        for i in 0..grad_mlp1.len() {
            for j in 0..grad_mlp1[0].len() {
                if self.mlp1_cache[i][j] <= 0.0 {
                    grad_mlp1[i][j] = 0.0;
                }
            }
        }
        
        let grad_hidden_from_mlp = self.mlp1.backward(&self.hidden_cache, &grad_mlp1, lr);
        
        let mut grad_hidden = vec![vec![0.0; embed_dim]; grad_output.len()];
        for i in 0..grad_output.len() {
            for j in 0..embed_dim {
                grad_hidden[i][j] = grad_output[i][j] + grad_hidden_from_mlp[i][j];
            }
        }
        
        // Attention residual: hidden = x + attention_out
        let grad_attention_out = grad_hidden.clone();
        
        let grad_context = self.output_layer.backward(&self.context_cache, &grad_attention_out, lr);
        
        // context = attn * v
        let attn_t = transpose(&self.attn_cache);
        let grad_v = mat_mul(&attn_t, &grad_context);
        
        let v_t = transpose(&self.v_cache);
        let grad_attn = mat_mul(&grad_context, &v_t);
        
        let grad_scores = softmax_backward(&grad_attn, &self.attn_cache);
        
        let scale = (embed_dim as f64).sqrt();
        let mut grad_scores_scaled = grad_scores.clone();
        for row in &mut grad_scores_scaled {
            for val in row {
                *val /= scale;
            }
        }
        
        // scores = q * k^T
        let k = &self.k_cache;
        let grad_q = mat_mul(&grad_scores_scaled, k);
        
        let scores_t = transpose(&grad_scores_scaled);
        let grad_k = mat_mul(&scores_t, &self.q_cache);
        
        let mut grad_qkv = vec![vec![0.0; embed_dim * 3]; grad_output.len()];
        for i in 0..grad_output.len() {
            for j in 0..embed_dim {
                grad_qkv[i][j] = grad_q[i][j];
                grad_qkv[i][j + embed_dim] = grad_k[i][j];
                grad_qkv[i][j + embed_dim * 2] = grad_v[i][j];
            }
        }
        
        let grad_x_from_qkv = self.qkv_layer.backward(&self.x_cache, &grad_qkv, lr);
        
        let mut grad_x = vec![vec![0.0; embed_dim]; grad_output.len()];
        for i in 0..grad_output.len() {
            for j in 0..embed_dim {
                grad_x[i][j] = grad_hidden[i][j] + grad_x_from_qkv[i][j];
            }
        }
        
        grad_x
    }
}

#[derive(Serialize, Deserialize, Clone)]
pub struct TextDiffusionModel {
    pub vocab_size: usize,
    pub embedding: BitLinear,
    pub blocks: Vec<BitDiTBlock>,
    pub head: BitLinear,
    pub embed_dim: usize,

    #[serde(skip)] x_cache: Matrix,
    #[serde(skip)] block_caches: Vec<Matrix>,
}

impl TextDiffusionModel {
    pub fn new(vocab_size: usize, embed_dim: usize, num_blocks: usize) -> Self {
        Self {
            vocab_size,
            embedding: BitLinear::new(vocab_size, embed_dim),
            blocks: vec![BitDiTBlock::new(embed_dim); num_blocks],
            head: BitLinear::new(embed_dim, vocab_size),
            embed_dim,
            x_cache: vec![],
            block_caches: vec![],
        }
    }

    pub fn resize_vocab(&mut self, new_vocab_size: usize) {
        if new_vocab_size > self.vocab_size {
            self.embedding.resize(new_vocab_size, self.embed_dim);
            self.head.resize(self.embed_dim, new_vocab_size);
            self.vocab_size = new_vocab_size;
        }
    }

    pub fn forward(&mut self, noisy_probabilities: &Matrix) -> Matrix {
        self.x_cache = noisy_probabilities.clone();
        let mut x = self.embedding.forward(noisy_probabilities);

        self.block_caches.clear();
        for block in &mut self.blocks {
            self.block_caches.push(x.clone());
            x = block.forward(&x);
        }

        let logits = self.head.forward(&x);
        softmax(&logits)
    }

    pub fn backward(&mut self, grad_output: &Matrix, lr: f64) {
        // Output from blocks was passed to head, so we need to know what that was.
        // Wait, self.block_caches only stores inputs to the blocks, not output of the final block.
        // Output of final block is the input to head.
        let head_input = if self.blocks.is_empty() {
            self.embedding.forward(&self.x_cache) // Just embedding
        } else {
            // we should re-forward final block or just cache it
            let mut x = self.embedding.forward(&self.x_cache);
            for block in &mut self.blocks {
                x = block.forward(&x);
            }
            x
        };

        let mut grad_x = self.head.backward(&head_input, grad_output, lr);

        for block in self.blocks.iter_mut().rev() {
            grad_x = block.backward(&grad_x, lr);
        }

        self.embedding.backward(&self.x_cache, &grad_x, lr);
    }
}