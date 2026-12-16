from itertools import islice

from .common import cli, records, stamp


def run(args):
    """Local OpenAI Whisper checkpoint and JSONL with id, path, text."""
    import soundfile
    import whisper

    model = whisper.load_model(str(args.model), device=args.device)
    clips = []
    for item in islice(records(args.data), args.num_clips):
        path = args.data.parent / item["path"]
        duration = soundfile.info(str(path)).duration
        start = stamp(args.device)
        text = model.transcribe(
            str(path),
            language="en",
            task="transcribe",
            temperature=0.0,
            beam_size=1,
            fp16=args.device != "cpu",
            verbose=None,
        )["text"]
        elapsed = stamp(args.device) - start
        if str(model.device) != args.device:
            raise ValueError("Whisper device mismatch")
        clips.append(
            {"id": item["id"], "text": text, "audio_duration_s": duration, "processing_time_s": elapsed}
        )
    return {"clips": clips}


def main(argv=None):
    cli(run, argv)


if __name__ == "__main__":
    main()
