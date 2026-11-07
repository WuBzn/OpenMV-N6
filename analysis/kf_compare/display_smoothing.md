# Retired 256-pixel display smoothing experiment

This experiment was rejected after visual review because the displayed boxes
lagged behind moving objects. The active 256×256 local replay and N6 script
again render the Kalman box directly. The comparison videos below are retained
as evidence of the tradeoff.

The experiment added a separate display box per track. Its centre used a 30 ms
exponential time constant; width and height used 60 ms. The smoother used
source-video `dt` locally. The Kalman box still drove matching.

At 29.97 FPS, the display box follows approximately 67% of each new Kalman
centre position and 43% of each new width/height estimate per frame. This
reduced visible jitter but introduced the lag seen in the side-by-side videos.

All runs use the same 256×256 `.pt` model and source frames 240–479. The reruns
have exactly the same track IDs and Kalman boxes as the original 256 output;
only rendering differs.

| Clip | Kalman centre roughness | Display centre roughness | Kalman width roughness | Display width roughness | Median display/Kalman centre separation |
| --- | ---: | ---: | ---: | ---: | ---: |
| 224022 | 2.80 | 1.79 | 4.98 | 2.00 | 2.71 px |
| 225926 | 14.05 | 8.71 | 18.11 | 6.68 | 8.09 px |
| 230528 | 14.43 | 9.19 | 13.26 | 5.63 | 7.07 px |

Roughness is RMS second difference in original-video pixels per frame squared.
Lower means smoother, but does not establish better localization accuracy.
The display/Kalman separation indicates the added lag; inspect the side-by-side
videos around rapid camera or object motion before increasing smoothing.

Side-by-side videos (left: active 256 Kalman box; right: retired smoother):

- [224022 road](224022_road/kf_256_vs_smooth_8s.mp4)
- [225926 motorcycles](225926_motorcycles/kf_256_vs_smooth_8s.mp4)
- [230528 city](230528_city/kf_256_vs_smooth_8s.mp4)

The deployment script has not been retested on the N6 hardware. Its model
input and FPS still need device verification.
