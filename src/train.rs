use anyhow::Result;
use burn::backend::ndarray::NdArray; // correct backend type in burn 0.20.1
use burn::data::dataset::Dataset; // brings dataset.get into scope
use burn::tensor::{Int, Tensor};

use crate::dataset::QADataset;
use crate::model::BaselineQAModel;

type B = NdArray<f32>;

pub fn run_training(epochs: usize, max_len: usize) -> Result<()> {
    let device = Default::default();

    let model = BaselineQAModel::<B>::new(32000, 256, &device);
    let dataset = QADataset::new(max_len);

    for epoch in 0..epochs {
        let sample = dataset.get(0).unwrap();

        // from_ints accepts slices (&[i32]) in burn 0.20.1
        let input_1d: Tensor<B, 1, Int> = Tensor::from_ints(sample.input_ids.as_slice(), &device);

        // define input (your error said input wasn't defined)
        let input: Tensor<B, 2, Int> = input_1d.reshape([1, max_len]);

        let (s, e) = model.forward(input);

        //  avoid mean() type inference issues; sum() is simpler/stable
        let loss: Tensor<B, 1> = s.clone().sum() + e.clone().sum();

        println!(
            "Epoch {}/{} | loss={:?}",
            epoch + 1,
            epochs,
            loss.into_scalar()
        );
    }

    Ok(())
}
