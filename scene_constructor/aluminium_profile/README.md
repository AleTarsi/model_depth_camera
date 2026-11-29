# Profiles: Source and Licence

The STL meshes in `40_Series/` are third-party models. They are **not** covered by the Apache-2.0 licence of the code in this repository: they are licensed under [Creative Commons Attribution-NonCommercial-ShareAlike 4.0 (CC BY-NC-SA 4.0)](https://creativecommons.org/licenses/by-nc-sa/4.0/).

| Files | Model | Author | Source |
|---|---|---|---|
| `40_Series/*.stl` | The Ultimate Aluminum Profile Package (80/20) | Maci Fox | [MakerWorld](https://makerworld.com/models/1362471) |

**Changes:** the meshes are used unmodified. At render time, `src/aluminium_profile.py` rescales them to the lengths requested in the scene configuration; the resized copies are temporary and deleted once the scene is built.

Under the licence terms, these meshes, and any modified versions of them you share, may only be used for non-commercial purposes, must credit the authors above, and must be shared under the same licence.
