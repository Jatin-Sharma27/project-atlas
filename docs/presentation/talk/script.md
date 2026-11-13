# ATLAS in Habitat: 10-minute talk script

Open `index.html` in Chrome or Edge (this folder, with `img/` and `video/` next to it). Keys: **→/←** slide, **V** play/pause the slide's videos (side-by-side videos start together), **R** restart them, **N** show the spoken script on screen, **F** full screen.

Each slide below has **Say** (the spoken script, timed) and **Understand it** (what's behind it, in plain language, so you can put it in your own words). Record at 1920×1080 and press **V** at the line marked **Press V**. Which videos to show: `../demo_videos/README.md`.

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

### Say

**[0:00–0:45]** So, imagine you drop a robot into a building it's never seen and just tell it: find the cushions. That's what ATLAS Navigator does, a paper out of UPenn from this year. As it drives, it builds a 3D map where every point also remembers what it looks like in words. So it can head for whatever matches 'cushions', and when it thinks it's there, it asks a vision-language model, LLaVA: is it in this picture? They tested it on a real robot over two kilometres. But here's the thing: six runs, each done once. They checked the map against labelled data, but never how often the robot actually finds what it's looking for.
*(115 words)*

### Understand it

- **What the slide says:** what ATLAS is, and that its evaluation leaves a hole.
- **Gaussian-splatting map:** the map is millions of small fuzzy 3D blobs. Each blob has a position, size and colour, and in ATLAS also 24 numbers describing what it "means".
- **Those 24 numbers:** CLIP-DINOiser turns every pixel into 512 numbers that describe its meaning. ATLAS compresses them to 24 (PCA) so the map fits in GPU memory. To ask "where is the sofa?", the word "sofa" is turned into the same kind of numbers and compared with every blob. High similarity = **relevance**.
- **Submaps → regions:** the map is cut into pieces about 2 m apart so only nearby pieces stay in memory; each piece is grouped into regions. The planner picks pieces/regions with high relevance.
- **LLaVA-OneVision:** a vision-language model: you give it an image and a question, it answers in words. The paper uses the small 0.5-billion-parameter version.
- **Competitive ratio 0.59:** shortest possible path ÷ path the robot drove. 1.0 = perfect route. It says nothing about whether the robot stopped at the right thing.
- **Labelled data in the paper:** used to grade the *map* (segmentation on 5 ScanNet scenes indoors; a recorded outdoor scene), not the navigation.
- **If asked "why not just run their code?":** it's written for a real robot (ROS, real sensors). We removed that layer and run their mapping and planning code inside a simulator.

## 2. The gap: the paper never measures how often it succeeds, or whether "found" is right  (0:50)

### Say

**[0:45–1:35]** And that's the gap we went after. The paper's headline number is path efficiency: how short the route was. That number can't tell you if the robot stopped at the wrong thing. They did use labelled data, but only to grade the map: ScanNet scenes indoors, their own recording outdoors. For navigation, the only ground truth was the length of the shortest path. So we moved ATLAS into a simulator where we know where every object is, ran lots of episodes, and counted every right and wrong stop. Then we built a better stop rule and put it head to head with the paper's: same episodes, same scoring. One caveat up front: we only test indoors.
*(117 words)*

### Understand it

- **What the slide says:** the paper can't tell us how often ATLAS finds the right thing; we measure exactly that.
- **Why path efficiency misses wrong stops:** it compares route lengths. If the robot confidently stops at a lamp instead of the TV, the route can still look efficient.
- **Our measures:** **success** = says "found" *and* ends within 2 m of the real object's footprint; **false stop** = says "found" anywhere else; **miss** = never says "found" (gives up or runs out of steps); **SPL** = success weighted by how short the path was (0 if it failed).
- **"Same episodes":** both stop rules start from the same place, facing the same way, with the same target. Everything is identical except the stop rule, so the difference is caused by the rule.
- **If asked "your metrics differ from the paper's, how can you compare?":** we don't compare our numbers with the paper's 0.59. We compare the paper's *stop rule* with ours inside the same system, with the same metrics.

## 3. ATLAS in Habitat-Sim: same mapping and planning code, one Python loop  (0:35)

### Say

**[1:35–2:10]** Here's our setup. We kept ATLAS's own mapping and planning code and wrapped it in one loop around Habitat, the simulator. A few things had to change: we refit the language compression for indoor images, we render on the CPU because the university's GPU slices don't do graphics, and we use Habitat's path follower instead of the paper's motion planner. Keep one thing in mind: our agent knows the floor plan, the real robot didn't. But it never knows where the objects are. And this is how to read the videos.
*(92 words)*

### Understand it

- **What the slide says:** how we run ATLAS and what the agent knows.
- **Habitat-Sim:** Meta's simulator. It renders what a camera would see inside 3D scans of real homes, and moves the agent around.
- **One step:** move forward 0.25 m or turn 10°. The map is updated every 4th step.
- **Compression refit:** the paper's 24-number compression was trained on everyday photos (COCO). On indoor simulator frames it blurred small objects, e.g. "chandelier" scored 0.02. Refit on our frames: 0.83.
- **CPU rendering:** the university's GPUs are split into slices that can run AI models but can't draw graphics, so Habitat draws on the CPU (~21 frames/s) while the GPU runs CLIP and LLaVA.
- **Navmesh ("floor plan"):** Habitat's map of where the agent can walk. Our agent uses it to explore and to drive to goals. The real robot had to work this out from its camera, so our navigation is easier. Both stop rules get it equally, so it doesn't favour either in the comparison.
- **Labels never steer the agent:** they're only used afterwards to score it.

## 4. Round 1: it runs end to end, and "finds" the TV by luck  (0:40)

### Say

**[2:10–2:50]** Round 1 is the paper's loop, straight port. It spins 360 degrees, then wanders: yellow stars mean exploring, a green star means ATLAS found something relevant. If something TV-like is close, it asks LLaVA, and one yes ends the run. **Press V.** It does say 'task complete'. But look: LLaVA said no four steps before it said yes, the TV's barely at the edge, four or five metres away, and the heatmap is lighting up the sofa. That's luck, not a find. And see it spinning in the middle? We first blamed a hole in the scan. We were wrong.
*(101 words)*

### Understand it

- **What the slide says:** the plain port runs, but its one success was luck.
- **How it works:** turn 360° first (36 steps) to build an initial map → explore (yellow ★) or go to the most relevant place (green ★) → if a "TV-like" pixel is within 2.5 m, ask LLaVA "Is there a tv in this image?" → one "yes" ends the run.
- **Why "luck":** LLaVA said "no" at step 432 and "yes" at 436 from almost the same spot; the TV was only at the edge of the frame, 4–5 m away; the heatmap was brightest on the sofa.
- **Why it spun for ~216 steps:** it ran out of goals. The explorer counted distant rooms as "seen" from far away, and the planner skips places close to where it has been. We first blamed a hole in the 3D scan because our snapshot frames happened to match one full turn, so it looked frozen.
- **No labels yet:** "right" or "wrong" could only be judged by looking at the video.
- **Video:** 12 frames per second, one frame per step (step ÷ 12 = seconds).

## 5. Round 2: demand two "yes" answers → never stops. Why: CLIP's false alarms  (0:40)

### Say

**[2:50–3:30]** So in Round 2 we got stricter. Two yeses in a row to stop, drop a goal if you're not making progress, and log every question we ask LLaVA along with the picture. Result: it never stops at all. And the logs told us why. CLIP thinks this lampshade is a TV, 0.998. LLaVA keeps saying no, and it's right. The logs also caught our Round 1 mistake: it wasn't stuck on a hole, it had simply run out of places to go. And the 'walking through walls'? Just the camera clipping a lamp. Zero collisions.
*(97 words)*

### Understand it

- **What the slide says:** requiring two yeses exposed the real problem: CLIP's false alarms.
- **New this round:** two consecutive yeses to stop; drop a goal after 20 steps with no progress; log every LLaVA question with its image.
- **The lampshade:** a dark rectangular lampshade looks like a switched-off TV to CLIP (relevance 0.998). LLaVA, looking at the full image, correctly said no. So the strict rule never stopped (450 steps, the limit).
- **"Through walls":** the camera sits 1.25 m high, but only the agent's floor-level body collides. Overhangs like lampshades pass through the camera. Habitat's collision flag: 0 collisions.
- **"Fixed later":** the lampshade problem is what Round 4's contrastive CLIP addresses.

## 6. Round 3: walk up and check twice → stops fast, but we can't tell if it's right  (0:50)

### Say

**[3:30–4:20]** Round 3: instead of asking from wherever it happens to be, the agent walks up and checks. What it's checking is the magenta star. It gets to about a metre and a half, turns to face it, and asks twice, from two slightly different spots. Both have to say yes, so one lucky answer can't end the run. A no gets a red cross. **Press V.** It stops in 39 steps. Great, except it's standing at the sofa, and LLaVA was asked about the whole picture. Did it find the TV? Honestly, we couldn't tell. We had no labels, and we couldn't see what LLaVA was even looking at. So next round, we fixed both.
*(116 words)*

### Understand it

- **What the slide says:** walking up and checking makes it stop fast, but without labels we can't score it.
- **Candidate:** pixels with relevance above 0.6 covering at least 0.3% of the image are turned into one 3D point using depth (the magenta ★).
- **Two-factor check:** the agent walks to 1.5 m, faces the spot (within 15°), asks LLaVA, moves slightly, asks again. It stops only if **both** answers are yes. One lucky "yes" can no longer end the run.
- **Red ×:** a spot that got a "no" is marked and ignored afterwards.
- **"Not found":** if no goals are left, it re-checks the best remaining spot, otherwise ends without claiming success.
- **Why we couldn't tell:** it confirmed at the sofa, and LLaVA was asked about the *whole* image, which had a dark rectangle far away. Maybe the TV, maybe not. No labels to check, and no way to see what LLaVA based its yes on.
- **What we added next:** object labels (to score), and LLaVA evidence maps: grey out parts of the image and watch how P(yes) changes, which shows the part of the image the answer depends on.

## 7. Round 4: our stop rule checks the candidate, not the whole image  (1:05)

### Say

**[4:20–5:25]** Round 4 is where our own stop rule comes in. The idea: ask about the candidate, not the whole room. Three pieces. First, CLIP now compares 'TV' against look-alikes, sofa, lamp, painting, instead of just 'background'. The sofa's TV score drops from 0.84 to 0.04. Second, we crop. We take the candidate's 3D spot, find it in the image, and cut out a square covering about three metres around it. That's the magenta box, and it's all LLaVA sees. Why three metres? This grid: crop too tight and a TV is just a black rectangle. Third, two looks, and the average has to be over a half. We also added a panel showing what LLaVA's answer is based on, and cyan diamonds marking the real objects. First numbers: 33 percent for the paper's rule, 58 for ours. But our rule was rejecting the real TV up close, and our scoring had bugs. So, preliminary.
*(155 words)*

### Understand it

- **What the slide says:** our stop rule asks about the candidate, not the whole image.
- **Contrastive CLIP:** normally each pixel is scored "TV vs background". We score "TV vs sofa, chair, table, lamp, lampshade, painting, picture frame, window, door, wall…" (minus the target itself). A pixel only counts if it looks more like a TV than like any look-alike.
- **The crop, step by step:** take the candidate's 3D point → project it into the current camera image → cut a square around it big enough to cover ~3 m of the scene at that distance (side = 3 m × focal length ÷ distance, kept between 128 and 240 pixels inside the 320×240 image) → send only that square to LLaVA.
- **P(yes):** instead of reading LLaVA's text, we take the probability that its next word is "yes". 0.9 = very sure yes, 0.1 = very sure no.
- **Why 3 m:** we tested 1.2 / 2 / 3 / 4 m crops (the grid). Tight crop: the TV is a featureless black rectangle (0.27). At 3 m the real TV scores ≥ 0.81 while lamp and painting stay ≤ 0.23.
- **Two looks:** asked twice, 10° apart; accept if the average > 0.5; reject immediately if the first < 0.3. These two thresholds are our choice (not tuned); 3 m was measured.
- **Third video panel:** the LLaVA evidence map from slide 6. **Cyan ◆:** real object positions from our labels, drawn only for viewers.
- **Labels:** we hand-marked TV, sofa, plants, dining table in the apartment by clicking them in rendered views.
- **Why "preliminary":** our rule walked too close for its second look and rejected the real TV (at ≤ 1.75 m it's just a black rectangle again), and our scoring used object centres instead of edges.
- **If asked "is 0.6 the paper's threshold?":** no. The paper gives no number; their released code uses 0.7 and asks within 6 m, our version of their rule uses 0.6 and 2.5 m. Both rules use the same 0.6, but it isn't the published setting.

## 8. Round 5: check from 2.5 m + live graphs → 25% (paper) vs 83% (ours)  (0:45)

### Say

**[5:25–6:10]** Round 5 fixes those. The agent checks from two and a half metres, never closer, takes its two looks, then walks in. And distance is measured to the edge of the object, not its centre. The videos also got a live graph: white is how far the real target is, cyan is CLIP's confidence, green means the target's in view, pink dots are LLaVA's answers. **Press V.** Same start, same task. The paper's rule stops three and a half metres out. Ours gets there in a third of the steps. Across the apartment: 25 percent versus 83.
*(98 words)*

### Understand it

- **What the slide says:** with the fixes, ours wins clearly in the apartment.
- **Check from 2.5 m:** never closer, so a TV still looks like a TV. Then **walk in to 1.2 m**, so a correct find isn't scored as a failure for stopping 2.5 m away.
- **Footprint distance:** distance to the nearest edge of the object on the floor, not its centre. A 2 m sofa's centre can be 1 m from where you stand next to it.
- **Graph strip:** white = distance to the real target; cyan = CLIP's highest relevance in view; green bands = target actually in view; pink dots = each LLaVA P(yes).
- **The video pair:** same start, same task. Ours finishes in 83 steps vs 245. Honest detail: the paper's "yes" was on an image that *did* contain the TV, but it stopped 3.5 m away, beyond the 2 m success radius.
- **12 episodes** = 4 targets (TV, sofa, plant, dining table) × 3 starts.

## 9. Round 5 results: both parts matter; map reuse saves steps; problems fixed  (0:40)

### Say

**[6:10–6:50]** Is it the contrast trick or the crop doing the work? Both. Take away contrastive CLIP and we drop to 58 percent; take away the crop and it's 75. Add simulated sensor noise and we still get 83 and 92. Reusing one map across tasks saves about half the steps. And the paper's memory-saving compression keeps only about a third of CLIP's labelling accuracy. We hit four problems this round: a crash, wrong labels from Habitat, duplicate starts, a missed plant. All fixed and re-scored. But remember, we designed the rule in this apartment, so it's not the fair test yet.
*(102 words)*

### Understand it

- **What the slide says:** both parts of our rule matter, and other Round 5 results.
- **Ablation:** remove one part and re-run. Without contrastive CLIP 58%, without the crop 75%, full rule 83%: contrastive CLIP matters most.
- **Noise:** depth gets noisier with distance (like a stereo camera) and the position estimate drifts each step. Ours still gets 83% (medium) and 92% (high), so it isn't relying on perfect sensors.
- **Map reuse:** TV → plant → table on one growing map vs each from scratch: same success, later tasks need 74 vs 159 steps (only 2 starts, so small sample).
- **Segmentation mIoU:** label every pixel by its best-matching word; for each class, overlap ÷ union with the true labels; average over classes. The paper's 24-number compression: 0.05 vs 0.16 for the full 512 numbers.
- **The four problems:** one crash stopped the whole batch (now each episode runs on its own and resumes); Habitat reported MP3D object boxes from the world origin (rebuilt from the 3D geometry); two seeds gave the same start position (fixed from Round 6); our labels missed a plant (added). Every fix re-scored both rules.
- **Why not the fair test:** we developed the rule while watching this apartment.

## 10. Round 6: unseen house 44% → 61%; a 14× bigger LLaVA doesn't help  (0:45)

### Say

**[6:50–7:35]** This is the fair test: a Matterport house we never touched while designing anything. **Press V.** Find the toilet. The paper's rule finishes its opening spin, hears one yes, and stops, with no toilet in sight. Ours keeps looking and finds it. Over 18 runs: 44 percent versus 61. We also wondered if the small LLaVA was the weak link, so we gave a model fourteen times bigger the exact same 410 questions. It did no better. Live, it made exactly the same decisions, until it ran out of GPU memory. The problem isn't who answers. It's what we ask.
*(101 words)*

### Understand it

- **What the slide says:** in an unseen house ours still wins, and a bigger LLaVA doesn't help.
- **The house:** Matterport3D scan `17DRP5sb8fy`, the only labelled Matterport house that's free without a licence. Never used while designing.
- **18 episodes** = 6 targets (TV, sofa, bed, toilet, sink, chair) × 3 different starts.
- **The toilet video:** the paper's rule asked right after the opening turn, got P(yes) 0.59 on an image with no toilet, and stopped. Ours kept searching and found it at step 220.
- **44% vs 61%:** later corrected to 50% vs 67% after the sofa label fix (next slide).
- **AUC:** pick one correct and one wrong candidate at random; AUC is how often the model gives the correct one the higher P(yes). 0.5 = coin flip, 1.0 = perfect. 0.75 vs 0.76: no real difference.
- **7B live run:** the 7B model takes 16 of our 24 GB GPU, so it crashed once the map grew, after 8 of 18 episodes. In those 8, every decision was identical. Replaying 7B on the logged images of all 54 episodes: 45 identical, 2 clear changes (one better, one worse).
- **"What we ask":** the remaining errors come from which candidate CLIP picks and what's in the crop.

## 11. Round 7: is the gain real? Sofa diagnosis + two more labelled houses  (0:45)

### Say

**[7:35–8:20]** Round 7: is this real, or did we get lucky in one house? First, the sofa we kept missing. In one case both rules stopped right next to this sectional, which the dataset calls a chair. Fix the label for both, and it's 50 versus 67. The other misses were real: ours thought these armchairs were a sofa. Then we added two more houses, ReplicaCAD, where every object's position is exact, and we locked the targets before running anything. **Press V.** The paper's rule stops by a lamp; ours walks to the sofa. 44 versus 89, and 11 versus 56. One catch: this wall monitor fools both rules into thinking it's a TV.
*(114 words)*

### Understand it

- **What the slide says:** we checked whether the gain is real.
- **The sofa:** in one start, both rules stopped at an L-shaped sofa that the dataset labels "chair" (it has cushions and a painting above it). We relabelled it and re-scored *both* rules: 50% vs 67%. In two other starts ours accepted a group of white armchairs: a real mistake.
- **ReplicaCAD:** an artist-made copy of a real Meta office apartment. Every piece of furniture is a separate named object at an exact position, so the labels can't be wrong. We used two furniture layouts of the same apartment.
- **Setup details:** we rebuilt the walkable floor with the furniture in it (otherwise the agent would walk through sofas); the kitchen units and fridge didn't load (our build has no physics engine), so the bike replaced the fridge as a target.
- **Fixed before running:** targets (TV, sofa, chair, plant, table, bike) and the rule that the desk monitor isn't a TV. The agent was unchanged.
- **The video pair:** paper's rule stops near a lamp and table with no sofa in view; ours confirms the sofa and stops 1 m from it.
- **The monitor:** both rules stopped at it for "TV". Counting it as a TV adds 4 successes to each, so the comparison doesn't change.

## 12. Our stop rule beats the paper's in every house: +35 points on unseen houses  (0:35)

### Say

**[8:20–8:55]** Put it all together. Each row is ours minus the paper's rule, on the same episodes. We're ahead in every house. Across the three we never tuned on, that's 35 points, somewhere between 18 and 51. In the 25 runs where the two rules disagreed, we were right 22 times. By chance, that's about two in ten thousand. So our stop rule beats theirs. What we can't say yet is how the whole system stacks up against other published navigators.
*(81 words)*

### Understand it

- **What the slide says:** across all houses ours wins, and it's very unlikely to be luck.
- **Each row:** ours minus the paper's rule, on the same episodes. The dot is the difference; the line is the 95% range.
- **95% range:** we resample start positions many times (bootstrap) and see how much the difference moves. Episodes from the same start aren't independent, so we resample starts, not single episodes.
- **The test (McNemar):** only episodes where the rules disagree tell you something. Unseen houses: 25 disagreements, ours right in 22. If both rules were equally good, a 22–3 split would happen about 2 times in 10,000 (p = 0.0002).
- **Unseen houses:** MP3D + the 2 ReplicaCAD layouts (54 paired episodes). The apartment is excluded because we designed the rule there.
- **What it doesn't say:** how the full system compares with other published navigators. That needs the standard benchmark (slide 14).

## 13. What these results do not show yet  (0:25)

### Say

**[8:55–9:20]** Now the honest part. Three new houses isn't many, and two of them are the same apartment with the furniture moved. Every house has its own traps, so we need a lot more. Our agent gets the floor plan for free. Our scoring is our own, not the standard benchmark. And look-alikes still fool both rules.
*(57 words)*

### Understand it

- **What the slide says:** the limits of what we can claim.
- **Few houses:** episodes in one house share its furniture and traps (the monitor only exists in ReplicaCAD, the armchairs only in MP3D). Three houses, two of them the same apartment, is a small sample of "houses in general".
- **Free floor plan:** makes navigation easier than for the real robot; it affects both rules equally.
- **Own scoring:** 2 m and 400 steps are our choices; the standard benchmark uses 1 m and 500 steps.
- **Also true:** labels were corrected three times (always for both rules, all logged); positions come from the simulator, not a drifting estimate (noise only simulated); indoor only.

## 14. Next: standardize the test, then move to HM3D  (0:35)

### Say

**[9:20–9:55]** So what's next? First, switch to the standard scoring everyone uses, one metre and 500 steps, and re-score everything, so our numbers mean the same as everyone else's. Second, more houses. We used this Matterport house because it's the only free labelled one, and ReplicaCAD for exact labels. HM3D has over a hundred labelled houses and official test episodes, so we'd get scale and comparability. Third, take away the free floor plan and let the agent build its own map, like the real robot. Thanks for watching.
*(88 words)*

### Understand it

- **What the slide says:** what we'd do next, in order.
- **Standard scoring (ObjectNav):** the common benchmark task "find an object of this category". Success if the agent stops within 1 m of the object, 500 steps max. Re-scoring our old episodes needs no GPU; numbers will drop but become comparable.
- **HM3D:** Habitat-Matterport 3D, about 1,000 scanned real buildings; 100+ have object labels, and there's an official set of test episodes. It needs a free academic Matterport account and token.
- **Why MP3D and ReplicaCAD so far:** MP3D's example house was the only free labelled Matterport house; ReplicaCAD has exact labels and no licence, but it's one apartment.
- **Own obstacle map:** build the walkable map from the agent's depth camera, as the real robot does, instead of using Habitat's.
- **Where details are:** every problem and fix is a numbered entry (A1–A56) in `docs/engineering_log.md`.

---

Log entry numbers (A30, A47, …) refer to `docs/engineering_log.md`: one row per problem with evidence, cause, fix and status. Other sources: `docs/rounds.md`, `outputs/stats/stats.md`.
