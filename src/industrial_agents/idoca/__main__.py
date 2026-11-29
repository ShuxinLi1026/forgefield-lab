"""Start the IDOCA Gradio application."""

import argparse
import logging


def main(argv=None):
    parser = argparse.ArgumentParser(description="Industrial Documents Analysis Agent")
    parser.add_argument("--host", default="0.0.0.0", help="Address to bind")
    parser.add_argument("--port", default=7860, type=int, help="Port to bind")
    parser.add_argument("--share", action="store_true", help="Create a public Gradio link")
    parser.add_argument("--debug", action="store_true", help="Enable debug logging")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto",
                        help="SmolDocling accelerator")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.debug else logging.INFO,
                        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")

    from .interface import create_interface

    create_interface(args.device).queue().launch(
        server_name=args.host, server_port=args.port, share=args.share, debug=args.debug,
    )


if __name__ == "__main__":
    main()
