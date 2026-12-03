"""Download the public datasets into data/raw/.

    uv run python scripts/download_data.py                # Duolingo HLR + ASSISTments 2009
    uv run python scripts/download_data.py assistments    # just one
"""

from stressbuddies.data.download import main

if __name__ == "__main__":
    main()
