# About this build

This documentation was built on **2026-12-29 21:12 UTC** from commit e3effc0 on branch master, for **hum 1.0.17** (from pyproject.toml).

#### WARNING
The documentation and the package may be misaligned:

- The documented version (1.0.17) is behind the latest release on PyPI (1.0.18): `pip install hum` gives newer code than these docs describe.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | e3effc00ba0636c3169571103f3d161b86235e1b |
| Branch              | master                                   |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/thorwhalen/hum        |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | thorwhalen/hum                                                                |
| Run          | 52614629751                                                                   |
| Ref          | refs/heads/master                                                             |
| Event commit | e3effc00ba0636c3169571103f3d161b86235e1b (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.36  |
| Sphinx   | 9.1.1   |
| docutils | 0.22.4  |
| Python   | 3.12.16 |

## Configuration as resolved

|               |                           |
|---------------|---------------------------|
| theme         | auto (Sphinx theme furo)  |
| accent        | #486300                   |
| api_generator | autosummary               |
| ignore        | tests/, scrap/, examples/ |
| agent_outputs | true                      |
| aggregates    | md                        |
| ai_artifacts  | true                      |

## Package on PyPI

Latest release: 1.0.18, newer than the documented version (1.0.17).

## Reproduce

```bash
git clone https://github.com/thorwhalen/hum && cd hum
git checkout e3effc00ba0636c3169571103f3d161b86235e1b
pip install "epythet==0.2.36"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
