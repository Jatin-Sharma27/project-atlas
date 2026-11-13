# ATLAS in Habitat: 10-minute talk script

Open `index.html` in Chrome or Edge (this folder, with `img/` and `video/` next to it). Keys: **→/←** slide, **V** play/pause the slide's videos (side-by-side videos start together), **R** restart them, **N** show this script on screen, **F** full screen.

Recording tip: record the browser window at 1920×1080; on video slides press **V** as you start the line marked **Press V**. Long videos play faster automatically (Round 1 at 2×, others 1.5×). Target total: about 9:40 (slide timings add up to 9:40), under the 10:00 limit.

| # | Slide | Time |
|---|---|---|
| 1 | ATLAS Navigator in Habitat: measuring when a language-driven robot is really "done" | 0:45 |
| 2 | The gap: the paper never measures how often it succeeds, or whether "found" is right | 0:50 |
| 3 | ATLAS in Habitat-Sim: same mapping and planning code, one Python loop | 0:40 |
| 4 | Round 1: it runs end to end, and "finds" the TV by luck | 0:40 |
| 5 | Round 2: demand two "yes" answers → never stops. Why: CLIP's false alarms | 0:35 |
| 6 | Round 3: walk up and check → stops fast, but we can't tell if it's right | 0:30 |
| 7 | Round 4: our stop rule + ground truth → first measured numbers | 0:45 |
| 8 | Round 5: fixed scoring → apartment 25% (paper) vs 83% (ours) | 0:50 |
| 9 | Round 5: one map, many tasks; and what the compression costs | 0:30 |
| 10 | Round 6: unseen house 44% → 61%; a 14× bigger LLaVA doesn't help | 0:45 |
| 11 | Round 7: is the gain real? Sofa diagnosis + two more labelled houses | 0:55 |
| 12 | Our stop rule beats the paper's in every house: +35 points on unseen houses | 0:35 |
| 13 | What these results do not show yet | 0:35 |
| 14 | Now: standardize the test, then move to HM3D | 0:45 |

## 1. ATLAS Navigator in Habitat: measuring when a language-driven robot is really "done"  (0:45)

**[0:00–0:45]** Hi, we're Jatin and Prasham. Our project takes a recent robotics paper, ATLAS Navigator from UPenn, and moves it into a simulator to test it properly. Quickly, what the paper does: a robot is dropped somewhere new and told in words what to find, like 'find cushions'. With just a camera it builds a 3D map where every point also stores a short language description, plans toward whatever matches the words, and asks a vision-language model, LLaVA, whether the target is in view to decide when it's done. They ran it on a real wheeled robot, indoors and outdoors, over 2 km. Their headline number: paths about 59% as efficient as the shortest possible path. Note the bottom line: six real runs, each done once, no success rate, and the authors themselves say they couldn't test it in simulation.

## 2. The gap: the paper never measures how often it succeeds, or whether "found" is right  (0:50)

**[0:45–1:35]** So what's the gap? The paper shows ATLAS *can* work, but not *how often* it works, and never checks whether its 'found' is actually right. Path efficiency is only computed on runs that reached the goal, so a robot that stops at the wrong object isn't counted as a failure anywhere. Is that worth addressing? We think yes, for two reasons: for any finding task, stopping at the wrong thing is the whole failure; and our very first run in simulation showed the stop decision is exactly where it breaks. So our project does three things differently: repeat many episodes in a simulator with ground-truth object positions, measure success and wrong stops, and then improve the stop decision and measure that against the paper's rule. To be fair about scope: we test small indoor homes, not the paper's kilometre-scale outdoors, and our simulated robot gets some help the real one didn't, which I'll come back to.

## 3. ATLAS in Habitat-Sim: same mapping and planning code, one Python loop  (0:40)

**[1:35–2:15]** Our setup. We removed the robot software and wrapped ATLAS's own mapping and planning code in one Python loop around Habitat. Every step the agent gets a colour and depth image; every 4th step the map is updated with language features; the planner picks a goal; the agent moves 25 cm or turns 10 degrees. Three changes we had to make: the paper's 24-number compression erased small objects, so we refit it on indoor frames; the university GPU slices have no graphics support, so Habitat renders on the CPU; and in place of the paper's motion planner we use Habitat's built-in path follower. That last one matters: Habitat gives our agent the walkable floor of the whole house, its navmesh. The real robot never had that. What the agent does NOT know, in any round, is where the objects are. Labels are used only to score it.

## 4. Round 1: it runs end to end, and "finds" the TV by luck  (0:40)

**[2:15–2:55]** Round 1, the first end-to-end run: find the TV in a scanned apartment. **Press V.** Top left is the camera, top right the 'how TV-like is each pixel' heatmap, bottom the top-down map. It ended 'task complete' at step 436. But look closely: LLaVA said 'no' four steps earlier, then 'yes'; the TV is only at the edge of the frame, the agent is 4 to 5 metres away, and the heatmap is brightest on the sofa, not the TV. There were no labels yet, so we could only judge this by eye, and by eye it was luck. Also, for about 216 steps it just turned in place. We first blamed a hole in the 3D scan; Round 2's logs proved that wrong.

## 5. Round 2: demand two "yes" answers → never stops. Why: CLIP's false alarms  (0:35)

**[2:55–3:30]** Round 2: same test, but the stop now needs two yeses in a row, and we log every LLaVA question with the image it saw. Result: not found in 450 steps. The logs explain why. CLIP scored this lampshade 0.998 'TV': a dark rectangle looks like a screen. LLaVA was asked three times and correctly said no every time. So Round 1's success hinged on a single unreliable yes. The logs also corrected our Round 1 mistake: the agent wasn't stuck at a scan hole, it had run out of goals and was spinning. We added stuck detection and a 'not found' ending. And the 'walking through walls' we thought we saw was the camera clipping through a lamp: zero collisions measured.

## 6. Round 3: walk up and check → stops fast, but we can't tell if it's right  (0:30)

**[3:30–4:00]** Round 3: walk up to the candidate, face it, and ask twice from two viewpoints. It stopped in 39 steps. But it walked to the sofa, and LLaVA was asked about the whole image, which contained a half-hidden dark rectangle far away. Was that a correct find? We honestly couldn't say. That's the real lesson of Rounds 1 to 3: without ground truth we can't score anything. So from Round 4 on, everything is measured against labelled object positions.

## 7. Round 4: our stop rule + ground truth → first measured numbers  (0:45)

**[4:00–4:45]** Round 4 is where our contribution starts: a reliable stop. Four parts. First, contrastive CLIP: score 'TV' against look-alikes like sofa, lamp, painting, not just background; the sofa's TV score dropped from 0.84 to 0.04. Second, walk to the candidate along the line it was seen from. Third, ask LLaVA about a crop around the candidate, not the whole image. This grid shows why the crop has to cover about 3 metres: a tight crop of a TV is a black rectangle, P(yes) 0.27; with 3 metres of context the real TV scores 0.8 and up, while the lamp and painting stay low. Fourth, two looks, average P(yes) above 0.5, then drive up. We hand-labelled the apartment: success means saying 'found' within 2 metres of a real object. The first numbers: paper 33%, ours 58%. But they were preliminary: we found scoring flaws, and our rule rejected the real TV when it looked from too close. Fixed in Round 5.

## 8. Round 5: fixed scoring → apartment 25% (paper) vs 83% (ours)  (0:50)

**[4:45–5:35]** Round 5 fixed those: verify from 2.5 metres, two looks, then a final approach; distance measured to the object's footprint. **Press V**: same start, same task. Left, the paper's rule stops at a wrong spot 3.5 metres from the TV. Right, ours rejects candidates and stops 1.6 metres from it. Over 12 episodes per method in the apartment: paper 25%, ours 83%. The ablations show both parts matter: without contrastive CLIP 58%, without the crop 75%. With simulated depth and pose noise ours kept 83 and 92%. Honest problems this round: one crash killed 38 episodes, finished in Round 6; Habitat's MP3D object boxes were wrong, so our first unseen-house scores were wrong; seeds 0 and 1 gave the same start; and our labels missed a plant. All found, documented and re-scored. Remember the apartment is where we designed the rule, so it's not a fair test on its own.

## 9. Round 5: one map, many tasks; and what the compression costs  (0:30)

**[5:35–6:05]** Two more Round 5 results, quickly. Part two of our contribution: ATLAS keeps one map, so a second task should be cheaper. TV, then plant, then dining table on one growing map, versus each from scratch: same success, 83%, but later tasks took 54% fewer steps. Small sample, two starts. And we repeated the paper's labelled-data test, segmentation quality: the 24-number compression the paper uses to save memory keeps only about a third of full CLIP's mIoU; refitting it on indoor images recovers part of it.

## 10. Round 6: unseen house 44% → 61%; a 14× bigger LLaVA doesn't help  (0:45)

**[6:05–6:50]** Round 6, the first fair test: a Matterport house we never tuned on, with the dataset's own labels and three distinct starts. **Press V**: 'find the toilet'. The paper's rule stops after 37 steps at the wrong place; ours rejects that and finds the toilet. Over 18 episodes: paper 44%, ours 61%. We also asked: is the small 0.5-billion-parameter LLaVA the weak link? We re-asked all 410 logged questions to the 14-times-larger 7B model on the same images. On our crop question both separate right from wrong equally well, AUC 0.75 versus 0.76, and both say yes to about half the wrong candidates. The live 7B run ran out of GPU memory after 8 episodes, every decision identical. A replay over 54 episodes: 45 identical, only 2 clear flips, one better, one worse. So the errors come from what we ask about, not who answers.

## 11. Round 7: is the gain real? Sofa diagnosis + two more labelled houses  (0:55)

**[6:50–7:45]** Round 7 asked: is our gain real, or luck in one house? First the sofa. Looking at what the agent saw: in one start, both rules stopped next to this L-shaped sectional, which the dataset labels as a 'chair'. We relabelled it and re-scored both rules: 50 versus 67%. The other sofa failures are real: ours took a group of white armchairs for a sofa. Second, statistics: 17 points in one house is not significant on its own, p = 0.45. So, third, we added two more houses we never tuned on: ReplicaCAD, an apartment whose furniture are named objects with exact positions. We fixed the targets before running, including that a wall-mounted desk monitor does not count as a TV. **Press V**: 'find the sofa'. The paper's rule stops at a table-and-lamp corner; ours finds the sofa. Results: 44 versus 89% and 11 versus 56%. The monitor fooled both rules; counting it would add four successes to each, so the comparison doesn't change. The job hit its time limit at 71 of 72 episodes; we re-ran the last one.

## 12. Our stop rule beats the paper's in every house: +35 points on unseen houses  (0:35)

**[7:45–8:20]** Putting it together. Each row is ours minus the paper's rule on the same episodes, with a 95% interval. Our rule is ahead in every house. Across the three houses we never tuned on, it adds 35 points of success, interval 18 to 51. In the 25 episodes where the two rules disagreed, ours was right 22 times: by chance that happens about 2 times in 10,000. That's the claim we can defend: our stop rule beats the paper's stop rule. What it doesn't yet show is how good the whole system is compared with other published navigators.

## 13. What these results do not show yet  (0:35)

**[8:20–8:55]** What we can't claim yet. Three unseen houses is a narrow sample: episodes in one house share the same furniture and the same traps, and two of our three are the same apartment rearranged. Our agent gets the walkable floor for free, which the real robot didn't. Our task and scoring are our own, 2 metres and 400 steps, not the standard benchmark, so our numbers aren't comparable to published ones. We tuned on the apartment. We fixed labels three times, always for both rules and documented. And look-alikes still fool both rules.

## 14. Now: standardize the test, then move to HM3D  (0:45)

**[8:55–9:40]** What we're doing now. One: standardizing. We're switching our scoring to the standard ObjectNav rules, a 1-metre success radius and 500 steps, and re-scoring every episode we have; our numbers will drop, but they'll mean the same as everyone else's. Two: moving to HM3D. We used the MP3D house because it's the only labelled Matterport house that's free without a licence, and ReplicaCAD because its labels are exact; but that's three houses, two of them the same apartment. HM3D has over a hundred labelled real houses and an official episode set covering 36 of them, so it fixes both the sample size and the comparability. It needs a free academic Matterport token, which we're requesting. Three: remove the walkable-floor privilege, so the agent builds its own obstacle map like the real robot. And four: attack the look-alike errors, testing ideas first offline on the 410 questions we already logged. Everything we did, every failure and fix, is in our engineering log and round notes. Thank you.

---

Sources for every number: `docs/engineering_log.md` (A1–A56 and the results table), `docs/rounds.md`, `outputs/stats/stats.md`.