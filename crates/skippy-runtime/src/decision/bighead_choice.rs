//! Frozen choice readout calibrated on option count and prompt length.

use anyhow::{Result, ensure};
use skippy_protocol::binary::{f16_bits_to_f32, f32_to_f16_bits};

pub(super) const SLOT_COUNT: usize = 26;
const BLOCK: usize = 32;

pub(super) struct ChoiceReadout {
    pub(super) weights: Vec<f32>,
    pub(super) qwen_temperature: f64,
    pub(super) trust: [f64; 5],
    pub(super) calibration: [f64; 4],
    pub(super) uniform_mass: f64,
}

impl ChoiceReadout {
    pub(super) fn probabilities(
        &self,
        answer: &[f32],
        logits: &[f32],
        pointer_temperature: f64,
        prompt_tokens: usize,
    ) -> Result<Vec<f32>> {
        let width = logits.len();
        ensure!(
            (2..=SLOT_COUNT).contains(&width) && prompt_tokens > 0,
            "choice readout requires a tokenized prompt and 2 through {SLOT_COUNT} options"
        );
        ensure!(
            !answer.is_empty() && self.weights.len() == SLOT_COUNT * answer.len(),
            "choice readout received the wrong answer-state width"
        );
        ensure!(
            pointer_temperature.is_finite()
                && pointer_temperature > 0.0
                && logits.iter().all(|v| v.is_finite())
                && answer.iter().all(|v| v.is_finite()),
            "choice readout requires finite hidden states and logits"
        );

        let mut pointer = distribution(logits.iter().map(|&x| f64::from(x)), pointer_temperature);
        let mut indices: Vec<usize> = (0..width).collect();
        indices.sort_by(|&a, &b| pointer[b].total_cmp(&pointer[a]));
        let (first, second) = (indices[0], indices[1]);
        let state = q8_activation(answer);
        let [first_token, second_token] = [first, second].map(|i| {
            let start = i * answer.len();
            self.weights[start..start + answer.len()]
                .iter()
                .zip(&state)
                .map(|(&w, &h)| f64::from(w) * f64::from(h))
                .sum::<f64>()
                / self.qwen_temperature
        });

        let margin = pointer[first] - pointer[second];
        let trust = self.trust[0] - softplus(self.trust[1]) * margin * 5.0
            + self.trust[2] * (width as f64 / 4.0).ln()
            + self.trust[3] * ((prompt_tokens as f64).ln_1p() / 8.0 - 0.5)
            + self.trust[4] * (pointer[first] - 0.5);
        let influence = 0.8 / (1.0 + (-trust).exp());
        let token_support = (second_token - first_token).clamp(-8.0, 8.0);
        let log_odds = (f64::from(logits[second]) - f64::from(logits[first])) / pointer_temperature
            + influence * token_support;
        let pair_mass = pointer[first] + pointer[second];
        pointer[first] = pair_mass * (-softplus(log_odds)).exp();
        pointer[second] = pair_mass * (-softplus(-log_odds)).exp();

        let length = ((prompt_tokens as f64 / 512.0).ln() / 3.0_f64.ln()).clamp(0.0, 1.0);
        let options = ((width as f64 / 4.0).ln() / (13.0_f64 / 4.0).ln()).clamp(-1.0, 1.5);
        let shape: f64 = self
            .calibration
            .iter()
            .zip([1.0, length, options, length * options])
            .map(|(beta, coordinate)| beta * coordinate)
            .sum();
        let temperature = (0.7 * shape.tanh()).exp();
        let result = distribution(pointer.into_iter().map(f64::ln), temperature);
        Ok(result
            .into_iter()
            .map(|p| ((1.0 - self.uniform_mass) * p + self.uniform_mass / width as f64) as f32)
            .collect())
    }
}

fn softplus(x: f64) -> f64 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

fn distribution(values: impl Iterator<Item = f64>, temperature: f64) -> Vec<f64> {
    let mut scaled: Vec<f64> = values.map(|v| v / temperature).collect();
    let maximum = scaled.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    for v in &mut scaled {
        *v = (*v - maximum).exp();
    }
    let total = scaled.iter().sum::<f64>();
    for v in &mut scaled {
        *v /= total;
    }
    scaled
}

/// Match the Q8_1 CUDA option-row projection used by the offline readout.
fn q8_activation(values: &[f32]) -> Vec<f32> {
    let mut projected = Vec::with_capacity(values.len());
    for block in values.as_chunks::<BLOCK>().0 {
        let factor = block.iter().map(|x| x.abs()).fold(0.0, f32::max) / 127.0;
        let rounded_factor = f16_bits_to_f32(f32_to_f16_bits(factor));
        projected.extend(block.iter().map(|&v| {
            if factor == 0.0 {
                return 0.0;
            }
            let ratio = v / factor;
            let rounded = if ratio < 0.0 {
                (ratio - 0.5).ceil()
            } else {
                (ratio + 0.5).floor()
            };
            rounded * rounded_factor
        }));
    }
    projected
}
