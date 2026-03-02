use anyhow::{Context, Result};
use std::path::Path;

pub fn extract_text_from_docx<P: AsRef<Path>>(path: P) -> Result<String> {
    let bytes = std::fs::read(&path)
        .with_context(|| format!("Failed to read docx bytes: {:?}", path.as_ref()))?;

    let doc = docx_rs::read_docx(&bytes).context("Failed to parse docx")?;

    let mut out = String::new();

    for child in doc.document.children {
        if let docx_rs::DocumentChild::Paragraph(p) = child {
            let mut line = String::new();

            for run in p.children {
                if let docx_rs::ParagraphChild::Run(r) = run {
                    for rc in r.children {
                        if let docx_rs::RunChild::Text(t) = rc {
                            line.push_str(&t.text);
                        }
                    }
                }
            }

            let trimmed = line.trim();
            if !trimmed.is_empty() {
                out.push_str(trimmed);
                out.push('\n');
            }
        }
    }

    Ok(out)
}
