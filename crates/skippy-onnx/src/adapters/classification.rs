//! ImageNet classification through the original MobileNetV2 ONNX graph.

use std::{num::NonZeroUsize, path::Path};

use anyhow::{Context, Result, ensure};
use image::{DynamicImage, imageops::FilterType};
use ort::value::Tensor;
use serde::Serialize;

use crate::execution::{Graph, SessionOptions};

use super::pixels;

const SIZE: u32 = 224;
const CLASSES: usize = 1000;

#[derive(Serialize)]
pub struct ClassScore {
    pub index: usize,
    pub score: f32,
}

pub struct Classifier {
    graph: Graph,
    input: String,
}

impl Classifier {
    pub fn load(path: &Path, options: &SessionOptions) -> Result<Self> {
        let graph = options.load(path)?;
        let [input] = graph.inputs() else {
            anyhow::bail!("image classifier must have one input")
        };
        let input = input.name().to_owned();
        Ok(Self { graph, input })
    }

    pub fn classify(
        &mut self,
        image: &DynamicImage,
        top_k: NonZeroUsize,
    ) -> Result<Vec<ClassScore>> {
        ensure!(
            top_k.get() <= CLASSES,
            "top_k must be between 1 and {CLASSES}"
        );
        pixels::validate_image(image)?;
        let resized = pixels::resize_rgb(image, SIZE, SIZE, FilterType::Triangle);
        let data = pixels::normalized_chw(&resized, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]);
        let tensor = Tensor::from_array(([1, 3, SIZE as usize, SIZE as usize], data))?;
        let outputs = self
            .graph
            .run(ort::inputs![self.input.as_str() => tensor])?;
        let mut candidates = (0..outputs.len()).filter_map(|index| {
            let (_, scores) = outputs[index].try_extract_tensor::<f32>().ok()?;
            (scores.len() == CLASSES).then_some(scores)
        });
        let scores = candidates
            .next()
            .context("missing image classifier scores")?;
        ensure!(
            candidates.next().is_none(),
            "ambiguous image classifier scores"
        );
        ensure!(
            scores.iter().all(|score| score.is_finite()),
            "nonfinite image classifier scores"
        );
        let mut ranked: Vec<_> = scores
            .iter()
            .copied()
            .enumerate()
            .map(|(index, score)| ClassScore { index, score })
            .collect();
        ranked.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.index.cmp(&b.index)));
        ranked.truncate(top_k.get());
        Ok(ranked)
    }
}
