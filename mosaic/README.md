# Mosaic poster generator

Tiled-silhouette poster: a hero bust cut into duotone tiles (grey / pink / blue) with white gutters,
supporting photos swapped into tiles, cut-out figures floating around it, and a pixel-font title.

```
pip install pillow numpy "rembg[cpu]"     # rembg = automatic background removal for cut-outs
python3 mosaic/poster.py mosaic/config.json            # -> mosaic/out/poster.png (2400x3600, 16x24in @150dpi)
python3 mosaic/poster.py mosaic/config.json --debug    # numbers every slot
```

Put photos in `mosaic/photos/` and set the `"photo"` paths in `config.json`:

| Slot | What to send |
|------|--------------|
| `hero` | Main person, head + shoulders, facing camera, high-res. Set `silhouette_from_photo: true` to trace their real outline. |
| `T1`–`T8` | Any photos (scenes, close-ups, other people) — they get cropped into tiles. |
| `C1`–`C7` | Full-body/action shots of people; backgrounds are removed automatically. |
| `GROUP` | Wide group shot for the bottom-left frame. |

Change `seed` for a different tile pattern; edit `title`, `credits`, `stickers` for text.
