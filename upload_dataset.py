#!/usr/bin/env python3
"""Upload the aligned training crops from data/normal and data/anomalous to Viam,
tagged `normal` / `anomalous` and added to one dataset, ready for `viam train`.

    python upload_dataset.py --dataset-id <ID>

Create the dataset first:  viam dataset create --org-id=<org> --name=armfarm10-bolts-aligned
Uses the same VIAM_API_KEY / VIAM_API_KEY_ID env vars as sort_loop.py.
"""
import argparse
import asyncio
import os
from pathlib import Path

from viam.app.viam_client import ViamClient
from viam.rpc.dial import DialOptions

PART_ID = os.environ.get("VIAM_PART_ID", "29c44351-07aa-4043-bfdf-a62f419315aa")  # armfarm10-main
ROOT = Path(__file__).resolve().parent


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-id", required=True)
    a = ap.parse_args()

    opts = DialOptions.with_api_key(api_key=os.environ["VIAM_API_KEY"],
                                    api_key_id=os.environ["VIAM_API_KEY_ID"])
    client = await ViamClient.create_from_dial_options(opts)
    dc = client.data_client
    try:
        for label in ("normal", "anomalous"):
            files = sorted((ROOT / "data" / label).glob("*.jpg"))
            print(f"{label}: {len(files)} files")
            for p in files:
                await dc.file_upload_from_path(
                    filepath=str(p), part_id=PART_ID,
                    component_type="rdk:component:camera", component_name="train-cam-aligned",
                    tags=[label], dataset_ids=[a.dataset_id])
                print(f"  up {p.name}")
    finally:
        client.close()


if __name__ == "__main__":
    asyncio.run(main())
