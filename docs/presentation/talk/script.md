# ATLAS in Habitat: 10-minute talk script

Open `index.html` in Chrome or Edge (this folder, with `img/` and `video/` next to it). Keys: **→/←** slide, **V** play/pause the slide's videos (side-by-side videos start together), **R** restart them, **N** show this script on screen, **F** full screen.

Recording tip: record the browser window at 1920×1080; on video slides press **V** at the line marked **Press V**. Long videos play faster automatically (Round 1 and the paper's Round 5 run at 2×, others up to 1.5×). Which videos to show if time is short: `../demo_videos/README.md`.

| # | Slide | Time |
|---|---|---|
| 1 | ATLAS Navigator in Habitat: measuring when a language-driven robot is really "done" | 0:45 |
| 2 | The gap: the paper never measures how often it succeeds, or whether "found" is right | 0:50 |
| 3 | ATLAS in Habitat-Sim: same mapping and planning code, one Python loop | 0:35 |
| 4 | Round 1: it runs end to end, and "finds" the TV by luck | 0:40 |
| 5 | Round 2: demand two "yes" answers → never stops. Why: CLIP's false alarms | 0:40 |
| 6 | Round 3: walk up and check twice → stops fast, but we can't tell if it's right | 0:50 |
| 7 | Round 4: our stop rule checks the candidate, not the whole image | 1:05 |
| 8 | Round 5: check from 2.5 m + live graphs → 25% (paper) vs 83% (ours) | 0:45 |
| 9 | Round 5 results: both parts matter; map reuse saves steps; problems fixed | 0:40 |
| 10 | Round 6: unseen house 44% → 61%; a 14× bigger LLaVA doesn't help | 0:45 |
| 11 | Round 7: is the gain real? Sofa diagnosis + two more labelled houses | 0:45 |
| 12 | Our stop rule beats the paper's in every house: +35 points on unseen houses | 0:35 |
| 13 | What these results do not show yet | 0:25 |
| 14 | Next: standardize the test, then move to HM3D | 0:35 |
| | **Total** | **9:55** |

## 1. ATLAS Navigator in Habitat: measuring when a language-driven robot is really "done"  (0:45)

**[0:00–0:45]** So, imagine you drop a robot into a building it's never seen and just tell it: find the cushions. That's what ATLAS Navigator does, a paper out of UPenn from this year. As it drives, it builds a 3D map where every point also remembers what it looks like in words. So it can head for whatever matches 'cushions', and when it thinks it's there, it asks a vision-language model, LLaVA: is it in this picture? They tested it on a real robot over two kilometres. But here's the thing: six runs, each done once. They checked the map against labelled data, but never how often the robot actually finds what it's looking for.
*(115 words)*

## 2. The gap: the paper never measures how often it succeeds, or whether "found" is right  (0:50)

**[0:45–1:35]** And that's the gap we went after. The paper's headline number is path efficiency: how short the route was. That number can't tell you if the robot stopped at the wrong thing. They did use labelled data, but only to grade the map: ScanNet scenes indoors, their own recording outdoors. For navigation, the only ground truth was the length of the shortest path. So we moved ATLAS into a simulator where we know where every object is, ran lots of episodes, and counted every right and wrong stop. Then we built a better stop rule and put it head to head with the paper's: same episodes, same scoring. One caveat up front: we only test indoors.
*(117 words)*

## 3. ATLAS in Habitat-Sim: same mapping and planning code, one Python loop  (0:35)

**[1:35–2:10]** Here's our setup. We kept ATLAS's own mapping and planning code and wrapped it in one loop around Habitat, the simulator. A few things had to change: we refit the language compression for indoor images, we render on the CPU because the university's GPU slices don't do graphics, and we use Habitat's path follower instead of the paper's motion planner. Keep one thing in mind: our agent knows the floor plan, the real robot didn't. But it never knows where the objects are. And this is how to read the videos.
*(92 words)*

## 4. Round 1: it runs end to end, and "finds" the TV by luck  (0:40)

**[2:10–2:50]** Round 1 is the paper's loop, straight port. It spins 360 degrees, then wanders: yellow stars mean exploring, a green star means ATLAS found something relevant. If something TV-like is close, it asks LLaVA, and one yes ends the run. **Press V.** It does say 'task complete'. But look: LLaVA said no four steps before it said yes, the TV's barely at the edge, four or five metres away, and the heatmap is lighting up the sofa. That's luck, not a find. And see it spinning in the middle? We first blamed a hole in the scan. We were wrong.
*(101 words)*

## 5. Round 2: demand two "yes" answers → never stops. Why: CLIP's false alarms  (0:40)

**[2:50–3:30]** So in Round 2 we got stricter. Two yeses in a row to stop, drop a goal if you're not making progress, and log every question we ask LLaVA along with the picture. Result: it never stops at all. And the logs told us why. CLIP thinks this lampshade is a TV, 0.998. LLaVA keeps saying no, and it's right. The logs also caught our Round 1 mistake: it wasn't stuck on a hole, it had simply run out of places to go. And the 'walking through walls'? Just the camera clipping a lamp. Zero collisions.
*(97 words)*

## 6. Round 3: walk up and check twice → stops fast, but we can't tell if it's right  (0:50)

**[3:30–4:20]** Round 3: instead of asking from wherever it happens to be, the agent walks up and checks. What it's checking is the magenta star. It gets to about a metre and a half, turns to face it, and asks twice, from two slightly different spots. Both have to say yes, so one lucky answer can't end the run. A no gets a red cross. **Press V.** It stops in 39 steps. Great, except it's standing at the sofa, and LLaVA was asked about the whole picture. Did it find the TV? Honestly, we couldn't tell. We had no labels, and we couldn't see what LLaVA was even looking at. So next round, we fixed both.
*(116 words)*

## 7. Round 4: our stop rule checks the candidate, not the whole image  (1:05)

**[4:20–5:25]** Round 4 is where our own stop rule comes in. The idea: ask about the candidate, not the whole room. Three pieces. First, CLIP now compares 'TV' against look-alikes, sofa, lamp, painting, instead of just 'background'. The sofa's TV score drops from 0.84 to 0.04. Second, we crop. We take the candidate's 3D spot, find it in the image, and cut out a square covering about three metres around it. That's the magenta box, and it's all LLaVA sees. Why three metres? This grid: crop too tight and a TV is just a black rectangle. Third, two looks, and the average has to be over a half. We also added a panel showing what LLaVA's answer is based on, and cyan diamonds marking the real objects. First numbers: 33 percent for the paper's rule, 58 for ours. But our rule was rejecting the real TV up close, and our scoring had bugs. So, preliminary.
*(155 words)*

## 8. Round 5: check from 2.5 m + live graphs → 25% (paper) vs 83% (ours)  (0:45)

**[5:25–6:10]** Round 5 fixes those. The agent checks from two and a half metres, never closer, takes its two looks, then walks in. And distance is measured to the edge of the object, not its centre. The videos also got a live graph: white is how far the real target is, cyan is CLIP's confidence, green means the target's in view, pink dots are LLaVA's answers. **Press V.** Same start, same task. The paper's rule stops three and a half metres out. Ours gets there in a third of the steps. Across the apartment: 25 percent versus 83.
*(98 words)*

## 9. Round 5 results: both parts matter; map reuse saves steps; problems fixed  (0:40)

**[6:10–6:50]** Is it the contrast trick or the crop doing the work? Both. Take away contrastive CLIP and we drop to 58 percent; take away the crop and it's 75. Add simulated sensor noise and we still get 83 and 92. Reusing one map across tasks saves about half the steps. And the paper's memory-saving compression keeps only about a third of CLIP's labelling accuracy. We hit four problems this round: a crash, wrong labels from Habitat, duplicate starts, a missed plant. All fixed and re-scored. But remember, we designed the rule in this apartment, so it's not the fair test yet.
*(102 words)*

## 10. Round 6: unseen house 44% → 61%; a 14× bigger LLaVA doesn't help  (0:45)

**[6:50–7:35]** This is the fair test: a Matterport house we never touched while designing anything. **Press V.** Find the toilet. The paper's rule finishes its opening spin, hears one yes, and stops, with no toilet in sight. Ours keeps looking and finds it. Over 18 runs: 44 percent versus 61. We also wondered if the small LLaVA was the weak link, so we gave a model fourteen times bigger the exact same 410 questions. It did no better. Live, it made exactly the same decisions, until it ran out of GPU memory. The problem isn't who answers. It's what we ask.
*(101 words)*

## 11. Round 7: is the gain real? Sofa diagnosis + two more labelled houses  (0:45)

**[7:35–8:20]** Round 7: is this real, or did we get lucky in one house? First, the sofa we kept missing. In one case both rules stopped right next to this sectional, which the dataset calls a chair. Fix the label for both, and it's 50 versus 67. The other misses were real: ours thought these armchairs were a sofa. Then we added two more houses, ReplicaCAD, where every object's position is exact, and we locked the targets before running anything. **Press V.** The paper's rule stops by a lamp; ours walks to the sofa. 44 versus 89, and 11 versus 56. One catch: this wall monitor fools both rules into thinking it's a TV.
*(114 words)*

## 12. Our stop rule beats the paper's in every house: +35 points on unseen houses  (0:35)

**[8:20–8:55]** Put it all together. Each row is ours minus the paper's rule, on the same episodes. We're ahead in every house. Across the three we never tuned on, that's 35 points, somewhere between 18 and 51. In the 25 runs where the two rules disagreed, we were right 22 times. By chance, that's about two in ten thousand. So our stop rule beats theirs. What we can't say yet is how the whole system stacks up against other published navigators.
*(81 words)*

## 13. What these results do not show yet  (0:25)

**[8:55–9:20]** Now the honest part. Three new houses isn't many, and two of them are the same apartment with the furniture moved. Every house has its own traps, so we need a lot more. Our agent gets the floor plan for free. Our scoring is our own, not the standard benchmark. And look-alikes still fool both rules.
*(57 words)*

## 14. Next: standardize the test, then move to HM3D  (0:35)

**[9:20–9:55]** So what's next? First, switch to the standard scoring everyone uses, one metre and 500 steps, and re-score everything, so our numbers mean the same as everyone else's. Second, more houses. We used this Matterport house because it's the only free labelled one, and ReplicaCAD for exact labels. HM3D has over a hundred labelled houses and official test episodes, so we'd get scale and comparability. Third, take away the free floor plan and let the agent build its own map, like the real robot. Thanks for watching.
*(88 words)*

---

Log entry numbers (A30, A47, …) refer to `docs/engineering_log.md`: one row per problem with evidence, cause, fix and status. Other sources: `docs/rounds.md`, `outputs/stats/stats.md`.