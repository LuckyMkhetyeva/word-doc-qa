use burn::{
    module::Module,
    nn::{Embedding, EmbeddingConfig, Linear, LinearConfig},
    tensor::{backend::Backend, Int, Tensor},
};

#[derive(Module, Debug)]
pub struct BaselineQAModel<B: Backend> {
    embed: Embedding<B>,
    start: Linear<B>,
    end: Linear<B>,
}

impl<B: Backend> BaselineQAModel<B> {
    pub fn new(vocab_size: usize, d_model: usize, device: &B::Device) -> Self {
        Self {
            embed: EmbeddingConfig::new(vocab_size, d_model).init(device),
            start: LinearConfig::new(d_model, 1).init(device),
            end: LinearConfig::new(d_model, 1).init(device),
        }
    }

    pub fn forward(&self, input_ids: Tensor<B, 2, Int>) -> (Tensor<B, 2>, Tensor<B, 2>) {
        let x = self.embed.forward(input_ids);
        let start = self.start.forward(x.clone()).squeeze::<2>();
        let end = self.end.forward(x).squeeze::<2>();
        (start, end)
    }
}
