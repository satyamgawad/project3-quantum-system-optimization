"""Command-line entry point for Project 3."""
from __future__ import annotations
import argparse
from pathlib import Path

ROOT=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser(description="Simulation-first coordinated quantum system optimization")
    p.add_argument('command',choices=['status','run','quick','dashboard-data'],nargs='?',default='status')
    args,rest=p.parse_known_args()
    if args.command=='status':
        print('Project 3: Coordinated Quantum-System Optimization')
        print('Framework: simulation-only; no hardware control')
        print('Research phases: implemented through Phase 10')
        print(f"Dashboard: {ROOT/'dashboard'/'index.html'}")
        return
    if args.command in ('run','quick'):
        import sys
        from experiments.run_study import main as run
        sys.argv=['run_study.py']+(['--quick'] if args.command=='quick' else [])+rest
        run(); return
    if args.command=='dashboard-data':
        from dashboard.build_data import main as build
        build(); return

if __name__=='__main__': main()
