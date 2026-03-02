#![allow(dead_code)]
use burn::data::dataset::Dataset;

#[derive(Clone)]
pub struct QASample {
    pub input_ids: Vec<i32>,
    pub _start_position: i32,
    pub _end_position: i32,
}

pub struct QADataset {
    samples: Vec<QASample>,
}

impl QADataset {
    pub fn new(max_len: usize) -> Self {
        let mut samples = Vec::new();
        for _ in 0..32 {
            samples.push(QASample {
                input_ids: vec![0; max_len],
                _start_position: 0,
                _end_position: 1,
            });
        }
        Self { samples }
    }
}

impl Dataset<QASample> for QADataset {
    fn get(&self, index: usize) -> Option<QASample> {
        self.samples.get(index).cloned()
    }

    fn len(&self) -> usize {
        self.samples.len()
    }
}
