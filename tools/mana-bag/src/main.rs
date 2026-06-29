// mana-bag — Unified bus recording and replay (the "rosbag" of Mana).
// ===================================================================
// Subcommands:
//   record   Subscribe and persist Frame/Entity/SceneEvent to disk
//   play     Publish frames from scenario or still-image source
//   info     Print metadata about a recording directory
//
// Merges the former mana-recorder and mana-replay binaries (MP-0002).

use clap::Parser;

mod info;
mod play;
mod record;

#[derive(Parser)]
#[command(name = "mana-bag", about = "Unified bus recorder and replay tool")]
struct Args {
    #[command(subcommand)]
    command: Command,
}

#[derive(clap::Subcommand)]
enum Command {
    /// Subscribe and persist bus traffic to disk
    Record(record::Args),
    /// Publish frames to the bus from a scenario or still image
    Play(play::Args),
    /// Print metadata about a recording directory
    Info(info::Args),
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt::init();
    let args = Args::parse();

    match args.command {
        Command::Record(args) => record::run(args).await,
        Command::Play(args) => play::run(args).await,
        Command::Info(args) => info::run(args),
    }
}
