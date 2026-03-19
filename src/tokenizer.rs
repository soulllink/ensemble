use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Serialize, Deserialize, Clone)]
pub struct DynamicMarkovTokenizer {
    // Map string token to its integer ID
    pub token_to_id: HashMap<String, usize>,
    // Map integer ID back to string token
    pub id_to_token: HashMap<usize, String>,
    // Transition counts: transition_counts[from_id][to_id] = count
    pub transition_counts: HashMap<usize, HashMap<usize, usize>>,
    // Transition probabilities: probabilities[from_id][to_id] = probability (0.0 to 1.0)
    pub probabilities: HashMap<usize, HashMap<usize, f64>>,
    
    // Regular expression for basic word/punctuation splitting
    #[serde(skip)]
    splitter: Option<Regex>,
}

impl DynamicMarkovTokenizer {
    pub fn new() -> Self {
        let mut tokenizer = Self {
            token_to_id: HashMap::new(),
            id_to_token: HashMap::new(),
            transition_counts: HashMap::new(),
            probabilities: HashMap::new(),
            splitter: Some(Regex::new(r"\w+|[^\w\s]").unwrap()),
        };

        // Add special tokens
        tokenizer.get_or_add_token("[PAD]");
        tokenizer.get_or_add_token("[UNK]");
        tokenizer.get_or_add_token("[MASK]");
        tokenizer.get_or_add_token("[START]");
        tokenizer.get_or_add_token("[END]");

        tokenizer
    }

    // Initialize regex after deserialization
    pub fn init_regex(&mut self) {
        if self.splitter.is_none() {
            // Using a broader regex that handles cyrillic correctly by splitting on whitespace or keeping words
            self.splitter = Some(Regex::new(r"[\wа-яА-ЯёЁ]+|[^\w\sа-яА-ЯёЁ]").unwrap());
        }
    }

    pub fn vocab_size(&self) -> usize {
        self.token_to_id.len()
    }

    pub fn get_or_add_token(&mut self, token: &str) -> usize {
        if let Some(&id) = self.token_to_id.get(token) {
            id
        } else {
            let new_id = self.token_to_id.len();
            self.token_to_id.insert(token.to_string(), new_id);
            self.id_to_token.insert(new_id, token.to_string());
            new_id
        }
    }

    // Basic tokenization splitting text into words and punctuation
    pub fn tokenize(&mut self, text: &str) -> Vec<usize> {
        self.init_regex();
        let mut ids = Vec::new();
        let tokens: Vec<String> = if let Some(regex) = &self.splitter {
            regex.find_iter(text).map(|cap| cap.as_str().to_lowercase()).collect()
        } else {
            Vec::new()
        };

        for token in tokens {
            let id = self.get_or_add_token(&token);
            ids.push(id);
        }
        ids
    }

    pub fn decode(&self, ids: &[usize]) -> String {
        let tokens: Vec<String> = ids.iter()
            .map(|&id| self.id_to_token.get(&id).cloned().unwrap_or_else(|| "[UNK]".to_string()))
            .collect();
        tokens.join(" ") // Basic joining, space before punctuation might need fixing
    }

    // Update Markov chain with a sequence of tokens
    pub fn update_chain(&mut self, sequence: &[usize]) {
        if sequence.is_empty() {
            return;
        }

        let start_id = self.token_to_id["[START]"];
        let end_id = self.token_to_id["[END]"];

        // Add START transition
        self.add_transition(start_id, sequence[0]);

        // Add sequence transitions
        for i in 0..sequence.len() - 1 {
            let from_id = sequence[i];
            let to_id = sequence[i + 1];
            self.add_transition(from_id, to_id);
        }

        // Add END transition
        self.add_transition(sequence[sequence.len() - 1], end_id);
        
        self.recalculate_probabilities();
    }

    fn add_transition(&mut self, from_id: usize, to_id: usize) {
        let from_entry = self.transition_counts.entry(from_id).or_insert_with(HashMap::new);
        *from_entry.entry(to_id).or_insert(0) += 1;
    }

    pub fn recalculate_probabilities(&mut self) {
        for (&from_id, counts) in &self.transition_counts {
            let total_transitions: usize = counts.values().sum();
            
            let prob_entry = self.probabilities.entry(from_id).or_insert_with(HashMap::new);
            prob_entry.clear();

            for (&to_id, &count) in counts {
                prob_entry.insert(to_id, count as f64 / total_transitions as f64);
            }
        }
    }

    // Get probability distribution for next token given current token
    pub fn get_next_token_probabilities(&self, current_id: usize) -> Vec<f64> {
        let vocab_size = self.vocab_size();
        let mut probs = vec![0.0; vocab_size];

        if let Some(transitions) = self.probabilities.get(&current_id) {
            for (&to_id, &prob) in transitions {
                if to_id < vocab_size {
                    probs[to_id] = prob;
                }
            }
        }
        
        // Smoothing / Fallback if no transitions found or vocabulary grew
        // Give a tiny uniform probability to all tokens to avoid absolute zeros
        let smoothing_factor = 1e-6;
        for p in &mut probs {
            if *p == 0.0 {
                 *p = smoothing_factor / vocab_size as f64;
            }
        }
        
        // Normalize
        let sum: f64 = probs.iter().sum();
        for p in &mut probs {
            *p /= sum;
        }

        probs
    }
}