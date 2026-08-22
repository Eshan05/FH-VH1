"""Run the existing two-sided gap audit separately from the baseline cache."""
import argparse

import cv2
import pandas as pd

import junction_holes as audit
from east_extent import tracks, gap_pairs
from east_replay import run, dest, check_settings
from junction_transfer import alignment

folder = dest/'gap-check'


def main(which):
    cv2.setNumThreads(2)
    check_settings()
    if which=='inspect':
        if (folder/'cases.csv').exists():
            raise FileExistsError('Check previous gap audit')
        k = tracks()
        k['path_id'] = k.track_id
        data = pd.read_csv(dest/'candidates.csv')
        pairs = list(gap_pairs(k,data))
        if not pairs:
            raise ValueError('No testable gaps')
        audit.inspect(folder,inputs=(k,alignment(run)),pairs=pairs)
    elif which=='detect':
        frames = pd.read_csv(folder/'frames.csv')
        if frames.inliers.min()<250 or frames.error.max()>1:
            raise ValueError('Check intervening registration')
        audit.detect(folder,matrices=alignment(run))
    elif which=='score':
        audit.score(folder,tracks=tracks())
        r = pd.read_csv(folder/'results.csv')
        print(r[['trial','before','after','mismatch','status','score','competitor_px','accepted']].to_string(index=False))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('step', choices=['inspect','detect','score'])
    main(parser.parse_args().step)
