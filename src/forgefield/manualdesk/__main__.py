"""Start ForgeField Manual Desk."""

import argparse
import logging

from . import APP_NAME


def main(argv=None):
    parser = argparse.ArgumentParser(prog="forgefield-manuals", description=APP_NAME)
    parser.add_argument("--bind", default="0.0.0.0", help="Listening address")
    parser.add_argument("--listen-port", default=7860, type=int, help="Listening port")
    parser.add_argument("--public-link", action="store_true", help="Create a public Gradio link")
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging")
    parser.add_argument("--compute", choices=["auto", "cpu", "cuda"], default="auto",
                        help="SmolDocling accelerator")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")

    from .desk_ui import build_manual_workspace

    build_manual_workspace(args.compute).queue().launch(
        server_name=args.bind, server_port=args.listen_port, share=args.public_link, debug=args.verbose,
    )


if __name__ == "__main__":
    main()
