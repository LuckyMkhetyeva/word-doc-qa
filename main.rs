mod dataset;
mod docx_loader;
mod infer;
mod model;
mod tokenizer_wrap;
mod train;

use anyhow::Result;
use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(name = "word-doc-qa")]
#[command(about = "Word Document Q&A with Rust + Burn", long_about = None)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    Extract {
        #[arg(long)]
        docx: String,
    },
    Train {
        #[arg(long, default_value_t = 2)]
        epochs: usize,
        #[arg(long, default_value_t = 128)]
        max_len: usize,
    },
    Infer {
        #[arg(long)]
        docx: String,
        #[arg(long)]
        question: String,
        #[arg(long, default_value_t = 128)]
        max_len: usize,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    match cli.command {
        Commands::Extract { docx } => {
            let text = docx_loader::extract_text_from_docx(docx)?;
            println!("{text}");
        }
        Commands::Train { epochs, max_len } => {
            train::run_training(epochs, max_len)?;
        }
        Commands::Infer {
            docx,
            question,
            max_len,
        } => {
            infer::run_inference(&docx, &question, max_len)?;
        }
    }

    Ok(())
}
