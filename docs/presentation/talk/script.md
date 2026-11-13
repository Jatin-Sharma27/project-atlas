# ATLAS in Habitat: 10-minute talk script

Open `index.html` in Chrome or Edge (this folder, with `img/` and `video/` next to it). Keys: **→/←** slide, **V** play/pause the slide's videos (side-by-side videos start together), **R** restart them, **N** show this script on screen, **F** full screen.

Recording tip: record the browser window at 1920×1080; on video slides press **V** at the line marked **Press V**. Long videos play faster automatically (Round 1 and the paper's Round 5 run at 2×, others up to 1.5×). Which videos to show if time is short: `../demo_videos/README.md`.

| # | Slide | Time |
|---|---|---|
| 1 | ATLAS Navigator in Habitat: measuring when a language-driven robot is really "done" | 0:40 |
| 2 | The gap: the paper never measures how often it succeeds, or whether "found" is right | 0:40 |
| 3 | ATLAS in Habitat-Sim: same mapping and planning code, one Python loop | 0:35 |
| 4 | Round 1: it runs end to end, and "finds" the TV by luck | 0:40 |
| 5 | Round 2: demand two "yes" answers → never stops. Why: CLIP's false alarms | 0:35 |
| 6 | Round 3: walk up and check twice → stops fast, but we can't tell if it's right | 0:50 |
| 7 | Round 4: our stop rule checks the candidate, not the whole image | 1:05 |
| 8 | Round 5: check from 2.5 m + live graphs → 25% (paper) vs 83% (ours) | 0:45 |
| 9 | Round 5 results: both parts matter; map reuse saves steps; problems fixed | 0:40 |
| 10 | Round 6: unseen house 44% → 61%; a 14× bigger LLaVA doesn't help | 0:45 |
| 11 | Round 7: is the gain real? Sofa diagnosis + two more labelled houses | 0:45 |
| 12 | Our stop rule beats the paper's in every house: +35 points on unseen houses | 0:35 |
| 13 | What these results do not show yet | 0:30 |
| 14 | Next: standardize the test, then move to HM3D | 0:35 |
| | **Total** | **9:40** |

## 1. ATLAS Navigator in Habitat: measuring when a language-driven robot is really "done"  (0:40)

**[0:00–0:40]** Hi, we're Jatin and Prasham. We took ATLAS Navigator, a 2026 robotics paper from UPenn, and moved it into a simulator to test it properly. The robot is told in words what to find. With only a camera it builds a 3D map in which every point also stores a language description, heads for whatever matches the words, and asks a vision-language model, LLaVA, whether the target is in view to decide it's done. They ran it on a real robot over 2 km, but each of six runs only once, and reported path efficiency, not how often it succeeds. Map quality they did check against labelled data.
*(109 words)*

## 2. The gap: the paper never measures how often it succeeds, or whether "found" is right  (0:40)

**[0:40–1:20]** That's the gap. The paper does use labelled data, but only to score the map: labelled ScanNet scenes indoors, and a scene they recorded outdoors. For navigation, its only ground truth is the length of the shortest path, measured with a rangefinder indoors and from Google Earth outdoors. So it shows ATLAS can work, but not how often, and never checks whether its 'found' is right. So we run many episodes in a simulator where we know where every object is, measure success and wrong stops, then build a better stop rule and compare it with the paper's rule on exactly the same episodes, with the same metrics. In scope: indoor homes only, not the paper's outdoor kilometres.
*(119 words)*

## 3. ATLAS in Habitat-Sim: same mapping and planning code, one Python loop  (0:35)

**[1:20–1:55]** Our setup: ATLAS's own mapping and planning code in one Python loop around Habitat. We refit the language compression for indoor images, render on the CPU because the cluster's GPU slices have no graphics, and use Habitat's path follower instead of the paper's motion planner. Important: in every round the agent knows the walkable floor of the whole house, which the real robot didn't, but never where objects are; labels only score it. And this is how to read our videos.
*(82 words)*

## 4. Round 1: it runs end to end, and "finds" the TV by luck  (0:40)

**[1:55–2:35]** Round 1 is the plain port. The agent first turns 360 degrees, then alternates: yellow stars explore the nearest unseen floor, a green star is ATLAS's relevant goal. When a TV-like pixel is within 2.5 metres it asks LLaVA, and one yes ends the run. **Press V.** It ended at step 436, but LLaVA said no four steps earlier, the TV is at the frame's edge 4 to 5 metres away, and the heatmap is brightest on the sofa. With no labels we judged by eye: luck. It also turned in place for 216 steps; we blamed a scan hole, wrongly.
*(102 words)*

## 5. Round 2: demand two "yes" answers → never stops. Why: CLIP's false alarms  (0:35)

**[2:35–3:10]** Round 2 changes three things: stopping needs two yeses in a row; if the agent makes no progress for 20 steps it drops its goal; and every LLaVA question is logged with the image it saw. Result: it never stops. The logs show why: CLIP scored this lampshade 0.998 'TV', and LLaVA correctly said no every time. They also corrected Round 1: the agent wasn't stuck at a hole, it had run out of goals and spun. And the 'walking through walls' we thought we saw was the camera clipping a lamp: zero collisions.
*(95 words)*

## 6. Round 3: walk up and check twice → stops fast, but we can't tell if it's right  (0:50)

**[3:10–4:00]** Round 3 adds walk-up-and-check. TV-like pixels become a 3D spot, shown as a magenta star. The agent walks to 1.5 metres, turns to face it, and runs a two-factor check: LLaVA must say yes twice in a row, from two different viewpoints, so a single lucky answer can't end the run. A 'no' marks the spot with a red cross; if no goals are left it re-checks the best remaining spot or ends 'not found'. **Press V.** It confirmed in 39 steps, but at the sofa, and LLaVA was asked about the whole image. Right or wrong? Without ground truth we couldn't tell. And up to here we also couldn't see what LLaVA was basing its answers on. So next round we added both: object labels to score the result, and a map of LLaVA's evidence to show why it said yes.
*(143 words)*

## 7. Round 4: our stop rule checks the candidate, not the whole image  (1:05)

**[4:00–5:05]** Round 4 is our new stop rule: check the candidate itself, not the whole image. The video gains new elements. The CLIP heatmap is now contrastive: 'TV' is scored against sofa, lamp, painting, so the sofa's TV score drops from 0.84 to 0.04. The agent walks to the candidate along the line it was seen from. Then we crop: we project the candidate's 3D point into the image and cut a square covering about 3 metres of the scene around it, the magenta box, and ask LLaVA about that crop; its answer is a probability. This grid shows why 3 metres: a tight crop of a TV is just a black rectangle. Two looks, mean above 0.5. A new third panel shows what LLaVA's answer rests on, and cyan diamonds mark the real objects from our labels, for display only. First numbers: 33 versus 58 percent, but preliminary: our rule rejected the real TV when it looked from too close, and our scoring had flaws.
*(166 words)*

## 8. Round 5: check from 2.5 m + live graphs → 25% (paper) vs 83% (ours)  (0:45)

**[5:05–5:50]** Round 5 fixes that: the agent verifies from 2.5 metres, takes two looks 10 degrees apart, then makes a final approach to 1.2 metres; and distance is measured to the object's footprint. Videos now carry a live graph strip: white is the distance to the real target, cyan CLIP's top score, green bands when the target is in view, magenta dots LLaVA's answers. **Press V.** Same start: the paper's rule stops 3.5 metres from the TV; ours rejects wrong candidates and stops at 1.6. Over 12 episodes in the apartment: 25 versus 83 percent.
*(95 words)*

## 9. Round 5 results: both parts matter; map reuse saves steps; problems fixed  (0:40)

**[5:50–6:30]** The ablations show both parts matter: without contrastive CLIP 58 percent, without the crop 75. With simulated depth and pose noise ours keeps 83 and 92. Reusing one map for TV, plant, then table cuts later tasks' steps by 54 percent. And the paper's 24-number compression keeps only about a third of CLIP's segmentation quality. Four problems this round: a crash that killed 38 episodes, wrong MP3D object boxes from Habitat, two seeds sharing a start, and a plant missing from our labels. All fixed and re-scored. Remember: the apartment is where we designed the rule.
*(97 words)*

## 10. Round 6: unseen house 44% → 61%; a 14× bigger LLaVA doesn't help  (0:45)

**[6:30–7:15]** Round 6 changes no agent code; it changes the test: an unseen Matterport house with corrected labels, three distinct starts, and runs that survive a crash. **Press V**: find the toilet. The paper's rule stops at step 37 in the wrong place; ours finds it. Over 18 episodes: 44 versus 61 percent. Is the small LLaVA the weak link? We re-asked all 410 logged questions to the 14-times-larger 7B model on the same images: equally good, AUC 0.75 versus 0.76. The live 7B run ran out of GPU memory after 8 episodes, every decision identical. The errors come from what we ask, not who answers.
*(106 words)*

## 11. Round 7: is the gain real? Sofa diagnosis + two more labelled houses  (0:45)

**[7:15–8:00]** Round 7 asks if the gain is real. First the sofa: in one start both rules stopped at this sectional, which the dataset labels 'chair'; we relabelled it and re-scored both rules: 50 versus 67. Elsewhere ours took white armchairs for a sofa, a real error. Then two more houses: ReplicaCAD, an apartment whose furniture positions are exact; we rebuilt its walkable floor to include the furniture and fixed the targets before running. **Press V**: the paper's rule stops at a lamp corner, ours finds the sofa. 44 versus 89 percent, and 11 versus 56. A wall monitor fooled both rules equally.
*(103 words)*

## 12. Our stop rule beats the paper's in every house: +35 points on unseen houses  (0:35)

**[8:00–8:35]** Putting it together. Each row is ours minus the paper's rule on the same episodes, with a 95% interval. Ours is ahead in every house. Over the three houses we never tuned on: plus 35 points, interval 18 to 51. Of 25 episodes where the two rules disagreed, ours was right in 22; by chance that happens about 2 times in 10,000. So our stop rule beats the paper's stop rule. It doesn't yet say how the whole system compares with published navigators.
*(84 words)*

## 13. What these results do not show yet  (0:30)

**[8:35–9:05]** Limits. Three unseen houses, two of them the same apartment rearranged; each house brings its own traps, so we need many more. The agent gets the walkable floor for free. Our scoring is our own, 2 metres and 400 steps. We designed the rule on the apartment, corrected labels three times for both rules, and look-alikes still fool both.
*(60 words)*

## 14. Next: standardize the test, then move to HM3D  (0:35)

**[9:05–9:40]** Next. First, standardizing: switch to the standard ObjectNav rules, 1 metre and 500 steps, and re-score everything, so our numbers mean the same as everyone else's. Second, HM3D: we used the MP3D house because it's the only free labelled Matterport house, and ReplicaCAD for exact labels; HM3D has over a hundred labelled houses and official episodes, so we get both more houses and comparable numbers. Third, let the agent build its own obstacle map instead of using Habitat's walkable floor. Thank you.
*(83 words)*

---

Log entry numbers (A30, A47, …) refer to `docs/engineering_log.md`: one row per problem with evidence, cause, fix and status. Other sources: `docs/rounds.md`, `outputs/stats/stats.md`.