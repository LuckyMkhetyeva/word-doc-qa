use anyhow::{anyhow, Result};
use tokenizers::{EncodeInput, Tokenizer};

pub struct TokenizerWrap {
    tok: Tokenizer,
}

impl TokenizerWrap {
    pub fn from_file(path: &str) -> Result<Self> {
        let tok = Tokenizer::from_file(path)
            .map_err(|e| anyhow!("Failed to load tokenizer file {path}: {e}"))?;
        Ok(Self { tok })
    }

    pub fn encode_qa(&self, question: &str, context: &str, max_len: usize) -> Result<Vec<i64>> {
        let enc = self
            .tok
            .encode(EncodeInput::Dual(question.into(), context.into()), true)
            .map_err(|e| anyhow!("Tokenization failed: {e}"))?;

        let mut ids: Vec<i64> = enc.get_ids().iter().map(|&x| x as i64).collect();

        if ids.len() > max_len {
            ids.truncate(max_len);
        } else if ids.len() < max_len {
            ids.extend(std::iter::repeat(0i64).take(max_len - ids.len()));
        }

        Ok(ids)
    }
}
