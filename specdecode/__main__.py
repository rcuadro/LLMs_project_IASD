"""Explicit experiment phases: no implicit launch of a full study."""
import argparse
import json
from .experiment import execute


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['prepare','validate','pilot','calibrate','evaluate','overlap','profile','analyze'])
    p.add_argument('--run',required=True)
    p.add_argument('--config',help='JSON configuration; required for prepare only')
    a=p.parse_args()
    if a.command=='prepare' and not a.config:p.error('prepare requires --config')
    result=execute(a.command,a.run,a.config)
    if result is not None:print(json.dumps(result,indent=2))

if __name__=='__main__':main()
