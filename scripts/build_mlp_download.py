"""Build the offline Python zip application from the current training modules."""
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT/'examples/summertalk_mlp.pyz'
MODULES = {
    'scripts': 'graph_run graph_schedule graph_stages graph_metrics run_retention',
    'src/world_model': 'activation_tail activation_use consolidation novelty potential scoring_experiment',
    'src/environments': 'graph_controls graph_reading',
    'src/data_generators': 'replay_labels',
}


def build():
    sources = {'__main__.py': 'examples/mlp_quickstart.py', 'LICENSE': 'LICENSE'}
    for directory, modules in MODULES.items():
        for name in modules.split():
            path = f'{directory}/{name}.py'
            sources[path] = path
    with ZipFile(TARGET, 'w') as archive:
        for folder in ('src', *MODULES):
            archive.writestr(ZipInfo(folder+'/__init__.py'), b'')
        for dest, src in sorted(sources.items()):
            archive.writestr(ZipInfo(dest), (ROOT/src).read_bytes(), compress_type=ZIP_DEFLATED)


if __name__ == '__main__':
    build()
