# 8. Publish smaller model files

**Context.** The published files of ZONOS3-Mini take 1161 MB to download and up to 1.5 GB
of memory, which is a lot for a phone. Some of their matrices are stored with more
precision than they need.

**Options.** Keep the published files; look for a smaller model; or store matrices with
fewer bits. We found no smaller model that keeps the voice as recognisable and covers the
same 43 languages. Going below eight bits saved little more and raised word errors.

**Decision.** Store the output layer of the backbone and the matrices of the decoder with
eight bits per value. `native/tools/shrink_model.cpp` makes the files, always with the same
bytes, and `core/models.json` names their origin. They are attached to a GitHub release of
this repository with the tag `models-1`, and new ones would get a new tag.

**Consequences.** 867 MB to download, about a third less memory and about a third less
computing. [The evaluation](../evaluation.md) found the same voices, and slightly more
misheard words. The project has to keep the release available: without it nobody can
install the models. The speaker encoder still comes from Zyphra.
