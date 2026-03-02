use anyhow::Result;
use burn::backend::ndarray::NdArray;
use burn::tensor::{Int, Tensor};

use crate::docx_loader::extract_text_from_docx;
use crate::model::BaselineQAModel;
use crate::tokenizer_wrap::TokenizerWrap;

type B = NdArray<f32>;

pub fn run_inference(docx: &str, question: &str, max_len: usize) -> Result<()> {
    let device = Default::default();

    // 1) Load document text
    let context = extract_text_from_docx(docx)?;

    // 2) Tokenize question + context
    let tok = TokenizerWrap::from_file("assets/tokenizer.json")?;
    let ids_i64 = tok.encode_qa(question, &context, max_len)?;

    // Burn int tensor input: use i32
    let ids: Vec<i32> = ids_i64.into_iter().map(|x| x as i32).collect();

    // 3) Create model
    let model = BaselineQAModel::<B>::new(32000, 256, &device);

    // 4) Build input tensor [1, max_len]
    let input_1d: Tensor<B, 1, Int> = Tensor::from_ints(ids.as_slice(), &device);
    let input: Tensor<B, 2, Int> = input_1d.reshape([1, max_len]);

    // 5) Forward pass
    let (s, e) = model.forward(input);

    // 6) Argmax over sequence dimension -> [batch]
    let start_tensor = s.argmax(1);
    let end_tensor = e.argmax(1);

    // 7) Convert to TensorData
    let start_data = start_tensor.into_data();
    let end_data = end_tensor.into_data();

    // 8) Read typed slices (Result -> unwrap), then index [0]
    let start_slice = start_data
        .as_slice::<i64>()
        .expect("Failed to read start index tensor data");
    let end_slice = end_data
        .as_slice::<i64>()
        .expect("Failed to read end index tensor data");

    let start_idx = start_slice[0];
    let end_idx = end_slice[0];

    println!("Predicted indices: start={}, end={}", start_idx, end_idx);
    Ok(())
}
