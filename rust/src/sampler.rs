#[derive(Debug, Clone)]
pub struct SamplerConfig {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub repeat_penalty: f32,
    pub seed: u64,
}

impl Default for SamplerConfig {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_k: 40,
            top_p: 0.95,
            min_p: 0.0,
            repeat_penalty: 1.0,
            seed: 42,
        }
    }
}

pub struct Sampler {
    cfg: SamplerConfig,
    rng: u64,
}

impl Sampler {
    pub fn new(cfg: SamplerConfig) -> Self {
        let seed = if cfg.seed == 0 { 1 } else { cfg.seed };
        Self { cfg, rng: seed }
    }

    pub fn sample(&mut self, logits: &[f32], recent_tokens: &[u32]) -> u32 {
        assert!(!logits.is_empty(), "logits cannot be empty");
        let mut adjusted = logits.to_vec();

        if (self.cfg.repeat_penalty - 1.0).abs() > 1e-6 {
            for &tok in recent_tokens {
                if let Some(v) = adjusted.get_mut(tok as usize) {
                    if *v > 0.0 {
                        *v /= self.cfg.repeat_penalty;
                    } else {
                        *v *= self.cfg.repeat_penalty;
                    }
                }
            }
        }

        if self.cfg.temperature <= 0.0 {
            return argmax(&adjusted);
        }

        for v in &mut adjusted {
            *v /= self.cfg.temperature;
        }

        let mut indexed: Vec<(usize, f32)> = adjusted.into_iter().enumerate().collect();
        indexed.sort_by(|a, b| b.1.total_cmp(&a.1));

        if self.cfg.top_k > 0 && self.cfg.top_k < indexed.len() {
            indexed.truncate(self.cfg.top_k);
        }

        let max_logit = indexed[0].1;
        let mut probs: Vec<(usize, f32)> = indexed
            .into_iter()
            .map(|(i, l)| (i, (l - max_logit).exp()))
            .collect();
        let sum: f32 = probs.iter().map(|(_, p)| *p).sum();
        for (_, p) in &mut probs {
            *p /= sum;
        }

        if self.cfg.min_p > 0.0 {
            let cutoff = probs[0].1 * self.cfg.min_p;
            probs.retain(|(_, p)| *p >= cutoff);
        }

        if self.cfg.top_p > 0.0 && self.cfg.top_p < 1.0 {
            let mut cum = 0.0f32;
            let mut keep = 0usize;
            for (_, p) in &probs {
                cum += *p;
                keep += 1;
                if cum >= self.cfg.top_p {
                    break;
                }
            }
            probs.truncate(keep.max(1));
        }

        let norm: f32 = probs.iter().map(|(_, p)| *p).sum();
        let r = self.next_f32() * norm;
        let mut acc = 0.0f32;
        for (idx, p) in &probs {
            acc += *p;
            if acc >= r {
                return *idx as u32;
            }
        }
        probs[0].0 as u32
    }

    fn next_f32(&mut self) -> f32 {
        let mut x = self.rng;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng = x;
        let v = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
        ((v >> 40) as f32) / ((1u32 << 24) as f32)
    }
}

pub fn argmax(values: &[f32]) -> u32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in values.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_and_repeat_penalty_behave_deterministically() {
        let logits = [0.1, 2.5, 1.9, -0.5];
        let mut greedy = Sampler::new(SamplerConfig::default());
        assert_eq!(greedy.sample(&logits, &[]), 1);

        // Strong repeat penalty pushes token 1 below token 2
        let mut penalized = Sampler::new(SamplerConfig {
            temperature: 0.0,
            repeat_penalty: 2.0,
            ..Default::default()
        });
        assert_eq!(penalized.sample(&logits, &[1]), 2);

        // Seeded stochastic sampling is reproducible
        let cfg = SamplerConfig {
            temperature: 0.8,
            top_k: 3,
            top_p: 0.9,
            seed: 1337,
            ..Default::default()
        };
        let mut s1 = Sampler::new(cfg.clone());
        let mut s2 = Sampler::new(cfg);
        assert_eq!(s1.sample(&logits, &[]), s2.sample(&logits, &[]));
    }
}
