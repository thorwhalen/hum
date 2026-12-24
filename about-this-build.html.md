# About this build

This documentation was built on **2026-12-24 06:17 UTC** from commit e0db914 on branch master, for **hum 1.0.17** (from pyproject.toml).

#### NOTE
Nothing suggests a mismatch: the tree was clean at the commit above, and the documented version is the one on PyPI.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | e0db914b9a984d134f4ff4b7d243e64d1605acee |
| Branch              | master                                   |
| Tags at this commit | 1.0.17                                   |
| Working tree        | clean                                    |
| Remote              | https://github.com/thorwhalen/hum        |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | thorwhalen/hum                                                                |
| Run          | 51524897105                                                                   |
| Ref          | refs/heads/master                                                             |
| Event commit | f16df1c7b084984b61ecd357209db78d2e3380a8 (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.32  |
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

Latest release: 1.0.17, the same as the documented version.

## Reproduce

```bash
git clone https://github.com/thorwhalen/hum && cd hum
git checkout e0db914b9a984d134f4ff4b7d243e64d1605acee
pip install "epythet==0.2.32"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
