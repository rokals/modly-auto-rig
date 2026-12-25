# Auto Rig for Modly

A [Modly](https://github.com/lightningpixel/modly) process extension that gives a character or a creature a skeleton and
skin weights, and keeps its textures. The work is done by [SkinTokens](https://github.com/VAST-AI-Research/SkinTokens),
through its C++ port [skin-tokens.cpp](https://github.com/localai-org/skin-tokens.cpp): no PyTorch, no CUDA.

## Install

Modly > Models > *Install from GitHub*, with this repository's URL. The model is 1.25 GB. Windows 10 or 11.

## Use

`... -> Texture Mesh -> Normal Bake -> Auto Rig -> Game Export -> Add to Scene`

The arms must be away from the body. The node draws the model in a few poses, in the `Previews` folder of the Modly
workspace (the log gives the path): look at them before going on.

| Setting | |
|---|---|
| Bone Names | Unreal Engine (adds a `root` bone), Mixamo for Unity and Godot, or as generated. Only for two-legged characters. |
| Turn | The AI has to see the front of the character. TRELLIS.2 models come out backwards, hence the half turn by default. |
| Try | Another number gives another skeleton. |
| Run On | Automatic uses the graphics card when it has room, and the CPU and RAM otherwise. |
| Search Width | About 0.6 GB of memory each. Lowered by itself on a small card. |
| Clean Skin Weights | Try it if a part follows a bone it only touches, such as hair on a shoulder. |

Click *Free memory* in Modly before running it, so that the other models leave the graphics card.

## Limits

An AI draws the skeleton: a strange body can get a strange one. Hair, clothes and body are one mesh here, so long hair
may follow the shoulders.

## Other systems

Build skin-tokens.cpp, then set `SKINTOKENS_CLI` to its `skintokens-cli`. The Windows engine is built by
`.github/workflows/engine.yml` and published in this repository's releases.

## Tests

`python -m pytest tests` (a stand-in replaces the AI).

## License

GPL-3.0. SkinTokens and its weights: MIT. skin-tokens.cpp: Apache-2.0.
