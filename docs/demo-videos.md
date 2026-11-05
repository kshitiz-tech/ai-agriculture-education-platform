# Drone-video demo clips

Local clips are in `data/agriculture/raw/demo-videos/` (ignored by Git). Open the
agriculture app's **Drone video** tab and upload either original MP4. The
matching `-annotated.mp4` files are pre-rendered backups for a presentation.

| Original clip | Runtime | Annotated backup | Source |
| --- | ---: | --- | --- |
| `farmland-road-5s.mp4` | 4.9 s | `farmland-road-5s-annotated.mp4` | [Pexels 4907896](https://www.pexels.com/video/drone-flying-over-an-agricultural-field-4907896/) |
| `agricultural-land-15s.mp4` | 14.5 s | `agricultural-land-15s-annotated.mp4` | [Pexels 4934480](https://www.pexels.com/video/drone-footage-of-a-agricultural-land-4934480/) |

Both clips are 1920×1080 MP4 and are under the app's 30-second and 60-MB
limits. They are **general farmland**, not verified ramie footage. The dummy
YOLO-style detector uses color cues; its boxes do **not** indicate confirmed
ramie disease. The 5-second clip has a more visible overlay for a live demo.

Pexels permits free use and modification under its [license](https://www.pexels.com/license/).
To re-download on another machine:

```bash
mkdir -p data/agriculture/raw/demo-videos
curl -fL https://www.pexels.com/download/video/4907896/ -o data/agriculture/raw/demo-videos/farmland-road-5s.mp4
curl -fL https://www.pexels.com/download/video/4934480/ -o data/agriculture/raw/demo-videos/agricultural-land-15s.mp4
```
