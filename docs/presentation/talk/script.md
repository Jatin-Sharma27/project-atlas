# ATLAS in Habitat: talk script (20-minute slot)

Open `index.html` in Chrome or Edge (this folder, with `img/` and `video/` next to it). Keys: **→/←** slide, **V** play/pause the slide's videos (side-by-side videos start together), **R** restart them, **N** show the spoken script on screen, **F** full screen.

Each slide below has **Say** (the spoken script, timed) and **Understand it** (what's behind it, in plain language, so you can put it in your own words). Record at 1920×1080 and press **V** at the line marked **Press V**. Which videos to show: `../demo_videos/README.md`.

| # | Slide | Time |
|---|---|---|
| 1 | ATLAS Navigator in a Habitat simulation | 0:45 |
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
| 13 | On ATLAS's own metric: less direct successes, but far more of them | 0:35 |
| 14 | What these results do not show yet | 0:25 |
| 15 | Part 1 as a journey: each round's answer raised the next question | 0:35 |
| 16 | From fixing ATLAS to extending it: tasks its authors say it can't do | 0:35 |
| 17 | Reproducing ATLAS: collision check reproduced, memory not on the paper's own camera path, the rest not comparable | 0:45 |
| 18 | ATLAS component by component: their code, two additions, three settings that differ | 0:30 |
| 19 | Official HM3D ObjectNav: ATLAS's own stop check 12%, ours 29% on the same 96 episodes | 0:40 |
| 20 | Eight abstract tasks on the paper's own house, answers fixed before any run | 0:40 |
| 21 | Abstract wording costs our agent 50 points, and our own fix hides the answers | 0:45 |
| 22 | LLM words: ours 4 → 9 of 24, the paper's rule stays at 4 | 0:50 |
| 23 | What's left: wrong LLM words; imagining before driving saves nothing | 0:40 |
| | **Total** | **15:55** |

## 1. ATLAS Navigator in a Habitat simulation  (0:45)

### Say

**[0:00–0:45]** So, imagine you drop a robot into a building it's never seen and just tell it: find the cushions. That's what ATLAS Navigator does, a paper out of UPenn from this year. As it drives, it builds a 3D map where every point also remembers what it looks like in words. So it can head for whatever matches 'cushions', and when it thinks it's there, it asks a vision-language model, LLaVA: is it in this picture? They tested it on a real robot over two kilometres. But here's the thing: six runs, each done once. They checked the map against labelled data, but never how often the robot actually finds what it's looking for.
*(115 words)*

### Understand it

**The one point:** ATLAS is a clever robot system, but its paper never measured how often it actually finds the thing it was asked for. That's the hole we fill.

**Walk through it (left card, then right card):**

Start with the task, because everyone gets it: you put a robot in a building it has never seen and tell it, in plain words, "find the cushions". No map in advance, no list of where objects are. Just a camera and a sentence.

ATLAS solves this in three moves. First, **it builds a map as it drives**. The map is made of millions of small fuzzy 3D blobs (that's what "Gaussian splatting" means). Each blob has a position, a size and a colour, like any 3D scan. The trick is that each blob *also* stores 24 numbers that describe what the blob *means*: "this bit looks like a chair", "this bit looks like a wall". Those numbers come from a model called CLIP-DINOiser, which gives every pixel 512 meaning-numbers. ATLAS squeezes them down to 24 so a whole building fits in GPU memory.

Second, **it decides where to go**. Turn the word "cushions" into the same kind of numbers, compare it with every blob, and you get a "relevance" score everywhere in the map. The map is cut into submaps and regions, and the planner heads for the region that scores highest. If nothing scores high yet, it explores.

Third, **it decides when it's done**. When it thinks it's near the target, it shows a camera image to a vision-language model, LLaVA, and asks "is there a cushion in this image?" If LLaVA says yes, the robot stops and declares success. Keep this third step in mind: the whole talk is about it.

Now the right card. They ran it on a real Jackal robot, indoors and in a park, over 2 km in total. Impressive scale. But: six runs, **each done once**. The number they report is the competitive ratio, which compares the shortest possible route to the route the robot drove. It's about efficiency. It never asks "was the thing it stopped at actually a cushion?" And there's no success rate, no repeats, no other method to compare against.

**Numbers to remember:** 24 numbers per blob (compressed from 512) · 6 runs, each once · 2 km+ · competitive ratio ≈ 0.59 (the robot's route was about 1.7× the shortest).

**If someone asks:**
- *"Did the paper use any labelled data?"* Yes, but to grade the **map**, on separate datasets. Indoors: 5 ScanNet scenes, scoring how well the map labels each 3D point (mIoU), against ConceptGraphs, HOV-SG and ConceptFusion. Outdoors: 500 images from their own recording; they compared rendered images with real ones, and for segmentation they generated the "true" masks with another model (Grounded SAM 2), because they had no human labels. None of this checks a navigation run.
- *"Six runs? I count seven in their table."* Table 3 has 2 indoor and 5 outdoor runs. One outdoor run (the pier) used a map built beforehand, so 6 were in unknown places.
- *"Why not just run their code?"* It's written for a real robot (ROS, live sensors). We removed that layer and run their own mapping and planning code inside a simulator.

## 2. The gap: the paper never measures how often it succeeds, or whether "found" is right  (0:50)

### Say

**[0:45–1:35]** And that's the gap we went after. The paper's headline number is path efficiency: how short the route was. That number can't tell you if the robot stopped at the wrong thing. They did use labelled data, but only to grade the map: ScanNet scenes indoors, their own recording outdoors. For navigation, the only ground truth was the length of the shortest path. So we moved ATLAS into a simulator where we know where every object is, ran lots of episodes, and counted every right and wrong stop. Then we built a better stop rule and put it head to head with the paper's: same episodes, same scoring. One caveat up front: we only test indoors.
*(117 words)*

### Understand it

**The one point:** path efficiency can't catch a wrong stop. We built a test where every stop is checked against where the objects really are, and we compare the paper's stop rule with ours on identical episodes.

**Walk through it (left card):**

Picture the failure the paper can't see: the robot is asked for a TV, it drives a nice short route, and confidently stops at a lamp. The competitive ratio looks fine, because the route was short. Nobody checked the lamp. So the questions that stay open are simple: how often does it work, and when it says "found", is it right?

The paper's only navigation "ground truth" was **the length of the shortest path**: measured with a rangefinder indoors and from GPS points in Google Earth outdoors. That tells you how long the route should have been, not what the robot stopped at.

**Walk through it (right card, the table, row by row):**

- **Where:** they had a real robot and ran each task once. We use Habitat-Sim and can run as many episodes as we like, from controlled starting positions.
- **Map quality:** both of us grade the map against labelled images with the same kind of score (mIoU). That's the one place our tests line up with theirs.
- **Navigation ground truth:** this is the key row. They had path length only. We have the labelled position of every object, so each run ends as a success, a false stop or a miss.
- **Metrics:** success rate, false-stop rate, miss rate, and SPL (success weighted by how efficient the path was), all with 95% confidence intervals.
- **Stop rule:** we run the paper's rule *and* our new one on the same episodes, so the only difference between them is the rule.
- **Scale:** be upfront here. We only test indoors; they also did kilometre-scale outdoor runs.

**Definitions to have ready:** **success** = says "found" and ends within 2 m of the edge of a real target object. **False stop** = says "found" anywhere else. **Miss** = never says "found" (gives up or runs out of steps). **SPL** = 1 for a success along the shortest path, less for a longer path, 0 for a failure.

**If someone asks:**
- *"Your numbers aren't the paper's numbers, how can you compare?"* We don't compare with their 0.59. We compare two stop rules inside the same system, same episodes, same scoring.
- *"Why is 'same episodes' important?"* Same start position, same facing direction, same target. Anything that differs in the result is caused by the stop rule.

## 3. ATLAS in Habitat-Sim: same mapping and planning code, one Python loop  (0:35)

### Say

**[1:35–2:10]** Here's our setup. We kept ATLAS's own mapping and planning code and wrapped it in one loop around Habitat, the simulator. A few things had to change: we refit the language compression for indoor images, we render on the CPU because the university's GPU slices don't do graphics, and we use Habitat's path follower instead of the paper's motion planner. Keep one thing in mind: our agent knows the floor plan, the real robot didn't. But it never knows where the objects are. And this is how to read the videos.
*(92 words)*

### Understand it

**The one point:** we kept ATLAS's own mapping and planning code, changed only what the simulator forced us to, and the agent never knows where objects are; it does get the floor plan.

**Walk through it (left card):**

Every step goes like this. Habitat draws what the camera sees, a colour image and a depth image. Every 4th step, the images go through CLIP-DINOiser and into ATLAS's 3D map. The planner picks a goal: either a relevant place, or the nearest bit of floor it hasn't seen. The agent moves 25 cm or turns 10°. And when something in view looks like the target, it asks LLaVA. That loop is the whole system.

Three things had to change. **The compression.** The paper's 24-number compression was fitted on everyday photos, and on our indoor simulator images it blurred small objects away: "chandelier" scored 0.02 on a frame full of chandeliers. We refit it on our own frames and it went to 0.83. **Rendering.** The university's GPUs are split into slices that can run AI models but can't draw graphics, so Habitat draws on the CPU at about 21 frames a second while the GPU runs CLIP and LLaVA. **Motion.** We didn't rebuild the paper's motion planner; Habitat's path follower drives the agent to each goal.

**Walk through it (right card):**

Be honest about what the agent knows. It has its camera images, the task word, and its exact position. It also has the **walkable floor of the whole house**, Habitat's navmesh. That's a real advantage: the robot had to discover where it could drive. But it never knows where any object is. Labels are only used afterwards, to score it. And both stop rules get the same floor plan, so it doesn't favour either one in the comparison.

Then point at the frame and teach the video layout once, because every later slide uses it: camera top left; top right, how much each pixel matches the word (blue low, red high); bottom, the top-down map. Grey is walkable floor, the blue line is the path, the arrow is the agent, a yellow star means "exploring", a green star means "going to a relevant place".

**If someone asks:**
- *"Isn't the navmesh cheating?"* For navigation, yes, it makes it easier, and we list it as a limitation. For the stop-rule comparison it doesn't matter, because both rules have it.
- *"Why 320×240?"* Speed on CPU rendering; the same resolution for both rules.

**Everything on the video screen (learn it here once; every video uses it):**

The frame has up to four layers, top to bottom. What appears depends on the round.

*1. Header bar (all rounds).* `ATLAS in Habitat | find tv | step 123 | <status>`. The step counter is the agent's clock: one step = one move or turn = one video frame. The status tells you what the agent is doing right now:
- `exploring`: heading for a yellow ★ (unseen floor).
- `semantic goal`: heading for a green ★ (ATLAS's planner picked a relevant place).
- `approaching candidate`: walking toward a magenta ★ (Round 3 and our rule only).
- `facing candidate`: turning on the spot until the candidate is within 15° of straight ahead.
- `LLaVA look 1/2: P(yes) 0.68`: the first of the two looks has been asked (Round 5+, ours). In Round 3 it reads `VLM yes 1/2, confirming`.
- `candidate rejected`: LLaVA said no; a red × appears.
- `confirmed: going to it`: both looks passed; the agent now drives in to 1.2 m.
- `TASK COMPLETE`: the agent declared "found". This is the last frame.
- `NOT FOUND`: nothing left to explore or check (our rule only; the paper's rule never gives up, it just runs out of steps).
- `task changed -> plant`: only in map-reuse runs, when the next task starts on the same map.

*2. Camera panels (2 panels in Rounds 1–3, 3 panels from Round 4 on).*
- **Left, "Agent camera":** exactly what the agent sees, 320×240.
- **Middle, CLIP heatmap:** how much each pixel matches the task word. Blue = no match, green/yellow = some, red = strong. Its title says `CLIP: 'tv'` for the paper's scoring (word vs background) and `CLIP (contrastive): 'tv'` for ours (word vs look-alikes). It only updates every 4th step (when the map updates), so while the agent turns it can lag a few frames behind the camera.
- **Right, "LLaVA: what its answer rests on" (Round 4+):** shows `LLaVA: not asked yet` (dark) until the first question. After that it shows the image of the **most recent** question, frozen until the next one, so it does not move every frame. Colour = how much LLaVA's answer changes when that part of the image is greyed out (red = the answer depends on this part). A **magenta box** on this panel is the crop LLaVA was actually asked about (our rule only; the paper's rule asks about the whole image, so no box). Bottom line: `step N  P(yes) = 0.76`, LLaVA's probability of "yes" for that question.

*3. Top-down map (all rounds).* Seen from above, scaled to fit. Legend text at its top left (Round 3+).
- **Grey area** = walkable floor (Habitat's navmesh); **black** = walls, furniture, outside.
- **Small coloured dots** = ATLAS's 3D map seen from above. Only blobs between 0.15 m and 1.9 m above the floor (furniture height; floor and ceiling removed), coloured like the heatmap: blue = irrelevant, red = matches the task word. Only the submaps currently on the GPU are drawn, so dots in rooms left far behind can disappear: those submaps were moved off the GPU, not deleted.
- **White rings** = ATLAS's regions (the groups its planner chooses between). Bigger ring = more relevant region.
- **Light-blue line** = the path walked so far.
- **Red dot with arrow** = the agent; the arrow is where the camera points.
- **Yellow ★** = exploration goal: the nearest walkable floor the camera hasn't seen yet. Appears when ATLAS's planner has nothing relevant to offer. It moves whenever the agent replans (every few map updates, on arrival, or after being stuck for 20 steps).
- **Green ★ during the search** = a waypoint from ATLAS's planner toward a relevant region. It marks where to go, not the object itself.
- **Magenta ★** (Round 3 and our rule only) = the candidate being checked. It sits **on the suspected object itself** (the 3D point of the TV-like pixels), not where the agent will stand. It appears the moment a candidate is detected and stays until it's confirmed or rejected.
- **Green ★ again, on the object** (our rule, Round 5+) = the candidate passed both looks; the same star turns green and the agent drives up to 1.2 m from it.
- **Red ×** (Round 3+) = a rejected candidate. Any new candidate within 1 m of a × is ignored, so the agent doesn't re-check the same lamp. A candidate is rejected if the first look is clearly no (P(yes) < 0.3), the average of two looks is 0.5 or less, it can't be reached, or the approach takes over 80 steps.
- **Cyan ◆** (Round 4+) = where the real objects of the target category are, from our labels (every instance, e.g. both plants). **The agent never sees these**; they're for the viewer.
- **Text at the bottom of the map:** before LLaVA is asked, map statistics (`maps 12  submaps 3  path 4.1 m`). After a question, LLaVA's latest answer: the paper's rule shows LLaVA's text ("Yes, there is a tv…"), ours shows `LLaVA on crop: P(yes) = 0.76 -> yes`.

*4. Live graph strip (Round 5+ only).* Time runs left to right, from step 0 to the step limit (`step 83 / 400` at the bottom).
- **White line** = distance from the agent to the nearest edge of a real target object (scale: the top-left label, e.g. `6 m`, down to 0). Going down = getting closer. It comes from the labels, so the agent doesn't know it.
- **Thin cyan line** = CLIP's highest score anywhere in the current view (0 to 1). It changes every 4th step. A spike means "something looks like the target".
- **Green vertical bands** = steps where a real target is actually in the camera's view (from the labels). Cyan spike *with* green = CLIP is seeing the real thing; cyan spike *without* green = a false alarm.
- **Magenta dots** = each LLaVA question, at the height of its P(yes). **Dashed purple line** = 0.5, the decision line: dots above it count as "yes".

The image on this slide is the last frame of Round 1, which has the older 2-panel layout (no LLaVA panel, no graph, no diamonds).

## 4. Round 1: it runs end to end, and "finds" the TV by luck  (0:40)

### Say

**[2:10–2:50]** Round 1 is the paper's loop, straight port. It spins 360 degrees, then wanders: yellow stars mean exploring, a green star means ATLAS found something relevant. If something TV-like is close, it asks LLaVA, and one yes ends the run. **Press V.** It does say 'task complete'. But look: LLaVA said no four steps before it said yes, the TV's barely at the edge, four or five metres away, and the heatmap is lighting up the sofa. That's luck, not a find. And see it spinning in the middle? We first blamed a hole in the scan. We were wrong.
*(101 words)*

### Understand it

**The one point:** the straight port works end to end, but its one "success" was luck. One "yes" from LLaVA is not enough evidence.

**Walk through it:**

Round 1 is the paper's loop with nothing added. It turns a full circle first, 36 steps, to seed the map. Then it explores (yellow stars) or heads for something relevant (green star). Whenever a TV-like pixel is within 2.5 m, it asks LLaVA "Is there a tv in this image?", and **a single "yes" ends the run**.

Play the video and let it end. It says task complete. Then take it apart. Four steps earlier, from almost the same spot, LLaVA said no. Then it said yes. Nothing had really changed: the TV is just at the edge of the frame, 4 to 5 metres away, and the heatmap is brightest on the sofa, not the TV. So the stop came from a coin-flip answer, not from finding the TV.

And the agent turned on the spot for about 216 steps in the middle of the run. Our first explanation was a hole in the 3D scan. That turned out to be wrong (next slide), and it's worth saying so: it shows why we started logging everything.

Last point: at this stage we had **no labels**. Whether a run was right or wrong could only be judged by watching the video. That's what Rounds 4 onward fix.

**Numbers to remember:** 436 steps · 14.5 m walked · "no" at step 432, "yes" at 436 · stopped 4–5 m from the TV.

**If someone asks:**
- *"How do I read the video's speed?"* One frame per step, 12 frames per second, shown at 2×.
- *"Why did it spin?"* It ran out of goals: the explorer counted far-away rooms as "seen", and the planner skips places near where it has been. We only learned this from the Round 2 logs.

**What you'll see (the deck plays it at 2×; times are deck time):**
- **0–1.5 s:** the agent turns a full circle on the spot (36 steps of 10°). Dots fill in on the map as the first views go into the 3D map. No stars yet: planning only starts after the circle.
- **From ~1.5 s:** stars appear. Yellow ★ = going to unseen floor; now and then a green ★ = ATLAS's planner found a relevant region. The light-blue path grows; the heatmap flickers red on dark objects.
- **~7.5–16.5 s:** the agent turns in place for ~216 steps. The arrow spins, the path doesn't grow, and the status keeps switching between `exploring` and `semantic goal`. This is "ran out of goals", not a scan hole.
- **~18 s (the end, step 436):** the header switches to `TASK COMPLETE` and the text under the map shows LLaVA's "yes". Pause on the last frame: the TV is only at the right edge of the camera, 4–5 m away, and the heatmap's red is on the sofa.

Not in this video yet (they came later): magenta ★, red ×, cyan ◆, the LLaVA panel, the graph strip. Round 1 asks LLaVA every 2nd map update (every 8 steps) whenever a relevant pixel (score > 0.6) is within 2.5 m; you only see LLaVA's latest answer in the text under the map.

## 5. Round 2: demand two "yes" answers → never stops. Why: CLIP's false alarms  (0:40)

### Say

**[2:50–3:30]** So in Round 2 we got stricter. Two yeses in a row to stop, drop a goal if you're not making progress, and log every question we ask LLaVA along with the picture. Result: it never stops at all. And the logs told us why. CLIP thinks this lampshade is a TV, 0.998. LLaVA keeps saying no, and it's right. The logs also caught our Round 1 mistake: it wasn't stuck on a hole, it had simply run out of places to go. And the 'walking through walls'? Just the camera clipping a lamp. Zero collisions.
*(97 words)*

### Understand it

**The one point:** demanding two yeses made the agent never stop, and the logs showed why: CLIP raises false alarms on dark rectangles, and LLaVA (correctly) rejects them.

**Walk through it:**

The obvious fix for a lucky "yes" is to ask for two in a row. We also added stuck detection (no progress for 20 steps, drop that goal) and, most importantly, we logged every question we asked LLaVA together with the exact image it saw.

Result: it never stopped. 450 steps, the limit. LLaVA was asked three times, about the sofa area, a lampshade and a painting, and said no every time. Correctly: none of them was the TV.

The picture is the key moment. At step 68 CLIP scores this lampshade as "tv" with 0.998, practically certain. To CLIP, a dark rectangle looks like a switched-off TV. So CLIP keeps sending the agent to the wrong things, and LLaVA keeps saying no. Being stricter just turned wrong stops into no stops.

The logs also cleared up two things from Round 1. The spinning wasn't a scan hole: the agent had run out of goals. And the moments where the camera seemed to go through walls were the camera clipping through a lamp; the agent's body had zero collisions in 450 steps.

**Numbers to remember:** 450 steps, not found · 3 questions, 3 correct "no"s · lampshade 0.998 · 0 collisions.

**If someone asks:**
- *"Why does the camera go through things?"* The camera sits 1.25 m up, but only the agent's body at floor level collides. Overhangs like lampshades pass through the camera's view.
- *"How did you fix the lampshade?"* Round 4's contrastive CLIP: score "tv" against look-alikes, not just "background".

**The picture, panel by panel (left to right).** It's the frame LLaVA saw at step 68 of Round 2, analysed again later (in Round 4) to understand the failure:
1. **Camera:** a dark lampshade on a lamp, a plant, a window. No TV anywhere.
2. **"CLIP tv-vs-background (max 0.98)":** the paper's scoring. The lampshade is bright red: CLIP is almost sure it's a TV. (The live run logged 0.998 on this frame; the re-analysis gives 0.98. Same story.)
3. **"CLIP contrastive (max 0.90)":** our scoring, TV vs look-alikes. Still red here. Be honest if asked: contrastive CLIP lowered the sofa a lot (0.84 → 0.04), but this lampshade stays high, which is why our rule also needs the crop check.
4. **"LLaVA where: max P(yes) 0.24":** we slide a window over the image and ask LLaVA "is there a tv?" about each piece. Every piece stays blue; the best is 0.24. No part of the image looks like a TV to LLaVA, and it's right.
5. **"LLaVA why: P(yes) 0.83":** asked about the **whole** image, LLaVA's yes-probability is 0.83. The coloured blocks show which parts that answer depends on (grey a block out, and the answer changes most where it's red). In the live Round 2 run LLaVA answered "No" in text; read as a probability, it leans yes. That's the point: a whole-image question is unreliable, while no small piece (panel 4) ever looks like a TV. So Round 4 asks about a crop.

This round has a video (demo 02), but the deck uses this still instead.

## 6. Round 3: walk up and check twice → stops fast, but we can't tell if it's right  (0:50)

### Say

**[3:30–4:20]** Round 3: instead of asking from wherever it happens to be, the agent walks up and checks. What it's checking is the magenta star. It gets to about a metre and a half, turns to face it, and asks twice, from two slightly different spots. Both have to say yes, so one lucky answer can't end the run. A no gets a red cross. **Press V.** It stops in 39 steps. Great, except it's standing at the sofa, and LLaVA was asked about the whole picture. Did it find the TV? Honestly, we couldn't tell. We had no labels, and we couldn't see what LLaVA was even looking at. So next round, we fixed both.
*(116 words)*

### Understand it

**The one point:** walking up to the candidate and checking twice from two spots makes it stop fast, but without labels we still couldn't tell whether it was right, so we added labels and a way to see what LLaVA looks at.

**Walk through it:**

Instead of asking LLaVA from wherever the agent happens to be, we make it go and look. The TV-like pixels are turned into one 3D spot using the depth image: that's the **magenta star**. The agent walks to about 1.5 m from it, turns to face it, and asks. Then it moves a little and asks again. It only stops if **both** answers are yes, from two different viewpoints. We call this the two-factor check: one lucky answer can no longer end the run. A spot that gets a "no" is crossed out in red and ignored from then on.

Play the video. It stops in 39 steps, much faster than before. Then the catch: it's standing at the **sofa**, and LLaVA was asked about the **whole** image, which had a dark rectangle further away. Maybe the TV, half hidden. Maybe not.

So we had two problems. We had no labels, so we couldn't score it. And we couldn't see what LLaVA based its "yes" on. Round 4 fixes both: hand-labelled object positions, and evidence maps that show which part of the image LLaVA's answer depends on.

**Numbers to remember:** 39 steps · checked at 1.5 m and 1.2 m · both "yes".

**If someone asks:**
- *"How is the candidate picked?"* Pixels with relevance above 0.6 covering at least 0.3% of the image; their depth gives one 3D point.
- *"What's an evidence map?"* Grey out parts of the image one at a time and watch how LLaVA's "yes" probability changes. The parts that change it most are what the answer rests on.

**What you'll see (plays at 1× and lasts only 5 s; play it twice if needed):**
- **0–3 s:** the opening 360° turn, as in Round 1.
- **~3 s (step 36):** a **magenta ★** appears on the map, on the sofa: the TV-like pixels were turned into one 3D point there. Status `approaching candidate`, then `facing candidate`.
- **~3.1–3.2 s (steps 37–38):** status `VLM yes 1/2, confirming`. The agent steps forward for the second viewpoint, LLaVA says yes again, and the header shows `TASK COMPLETE`.
- No red × in this run: nothing was rejected.

New on screen this round: the magenta ★, the red × (when a candidate is rejected) and the legend text on the map. Still missing: the LLaVA panel, cyan ◆ and the graph strip. That's exactly why we couldn't tell whether it was right.

## 7. Round 4: our stop rule checks the candidate, not the whole image  (1:05)

### Say

**[4:20–5:25]** Round 4 is where our own stop rule comes in. The idea: ask about the candidate, not the whole room. Three pieces. First, CLIP now compares 'TV' against look-alikes, sofa, lamp, painting, instead of just 'background'. The sofa's TV score drops from 0.84 to 0.04. Second, we crop. We take the candidate's 3D spot, find it in the image, and cut out a square covering about three metres around it. That's the magenta box, and it's all LLaVA sees. Why three metres? This grid: crop too tight and a TV is just a black rectangle. Third, two looks, and the average has to be over a half. We also added a panel showing what LLaVA's answer is based on, and cyan diamonds marking the real objects. First numbers: 33 percent for the paper's rule, 58 for ours. But our rule was rejecting the real TV up close, and our scoring had bugs. So, preliminary. Checking a candidate with a vision-language model before stopping is not new on its own: CLOSER, STRIVE and ZONDA do versions of it, and they are on the footer. What we add is measuring it inside ATLAS.
*(192 words)*

### Understand it

**The one point:** our stop rule asks about the candidate, not the whole room. It has three parts: contrastive CLIP, a crop around the candidate, and two looks.

**Walk through it (left card, three parts):**

**Part 1, contrastive CLIP.** Normally each pixel is scored "TV versus background". A lampshade beats "background" easily. We score "TV versus sofa, lamp, lampshade, painting, window, door…", so a pixel only counts if it looks more like a TV than like any of those look-alikes. The sofa's TV score drops from 0.84 to 0.04, and the real TV still keeps 0.98. Fewer wrong candidates from the start.

**Part 2, the crop.** We take the candidate's 3D point, find where it lands in the current camera image, and cut out a square around it covering about 3 metres of the scene. That's the magenta box, and it's **all LLaVA sees**. Now the question really is "is *this thing* a TV?", not "is there a TV somewhere in this room?" Instead of reading LLaVA's text answer we take the probability that it says "yes", P(yes), so we get a number rather than a coin flip.

**Part 3, two looks.** Ask twice, 10° apart, and accept if the average P(yes) is above 0.5. If the first look is below 0.3, reject right away and move on.

We also added two things to the video: a third panel with LLaVA's evidence map, and cyan diamonds showing where the real objects are. The diamonds are just for viewers; the agent doesn't see them. And we hand-labelled the apartment, so each run can be scored: success means it said "found" and ended within 2 m of a real object.

**Walk through it (middle, the grid):** why 3 metres? We measured it. Tight crop: the TV is a featureless black rectangle and LLaVA gives it 0.27. At 3 m of context the real TV scores above 0.8, while the lamp and painting stay low. That's the number we picked.

**Walk through it (right card):** first numbers: 33% success for the paper's rule, 58% for ours, and false stops fall from 67% to 25%. But call it preliminary, because we found problems. Our rule walked too close for its second look and rejected the real TV (from under 1.75 m it's a black rectangle again, P 0.20). Our scoring used object centres and an unfair shortest path. And a map-reuse bug ended one task after a single step. All fixed in Round 5.

**If someone asks:**
- *"Isn't this already published?"* The idea of checking a candidate with a vision-language model before stopping, yes: CLOSER (Wu et al. 2026, arXiv:2610.28476), STRIVE (arXiv:2505.06729) and ZONDA (arXiv:2607.21025, which also uses several views and context). They are cited on the slide footer. We don't claim the check is new; what's ours is measuring it inside ATLAS, against ATLAS's own check, on the same episodes.
- *"Did you tune the 0.5 and 0.3?"* No, they're our choices. The 3 m was measured.
- *"Is 0.6 the paper's relevance threshold?"* The paper doesn't give one. Their released code uses 0.7 and asks within 6 m; our version of their rule uses 0.6 and 2.5 m. Both rules use the same 0.6, so the comparison is fair, but it isn't the published setting.

**The grid in the middle, explained:** each row is one object seen through the crop; each column is how much scene the crop covers (1.2, 2, 3, 4 m). The yellow number is LLaVA's P(yes) for "is there a tv?".
- **Rows 1–3, the real TV** from three positions. The magenta boxes in row 1 show how big each crop is in the original image. At 1.2 m the crop is just a black rectangle: 0.27, LLaVA can't tell it's a TV. From 2 m up it's 0.72–0.86, because the table and wall around it make it recognisable.
- **Row 4, the lampshade** (the Round 2 false alarm): tight crop 0.57, a worrying "maybe"; at 3 m it falls to 0.23.
- **Row 5, a painting:** 0.17 → 0.06.
- **Row 6, a plant:** 0.21 → 0.05.
- So at **3 m** every real-TV view scores 0.81 or more and every look-alike 0.23 or less. That gap is why we chose 3 m: tighter and the TV looks like nothing; 4 m adds nothing.

**Why no video on this slide:** Round 4's runs were short test runs without usable video. Round 5's videos show the same rule after the fixes.

## 8. Round 5: check from 2.5 m + live graphs → 25% (paper) vs 83% (ours)  (0:45)

### Say

**[5:25–6:10]** Round 5 fixes those. The agent checks from two and a half metres, never closer, takes its two looks, then walks in. And distance is measured to the edge of the object, not its centre. The videos also got a live graph: white is how far the real target is, cyan is CLIP's confidence, green means the target's in view, pink dots are LLaVA's answers. **Press V.** Same start, same task. The paper's rule stops three and a half metres out. Ours gets there in a third of the steps. Across the apartment: 25 percent versus 83.
*(98 words)*

### Understand it

**The one point:** with the fixes, our rule wins clearly in the apartment, 25% versus 83%, and the live graph lets you see why in the video.

**Walk through it:**

Two fixes from Round 4's problems. The agent now **checks from 2.5 m and never closer**, so a TV still looks like a TV, takes its two looks, and only then walks in to 1.2 m. Without that final walk-in, a correct find 2.5 m away would be scored as a failure. And we now measure distance to the object's **footprint**, its edge on the floor, not its centre: a 2 m sofa's centre can be a metre away from where you're standing right next to it.

Teach the graph strip before playing: white line, how far the real target is; cyan, CLIP's highest relevance in view; green band, the target is actually in view; pink dots, each LLaVA answer as P(yes).

Play both videos: same start, same task, "tv". The paper's rule stops 3.5 m away; in fairness, its "yes" was on an image that did contain the TV, but 3.5 m is outside the 2 m success radius. Ours confirms and walks in, in about a third of the steps (83 versus 245).

Across the apartment: 12 episodes per rule, 4 targets times 3 starts. The paper's rule succeeds 25% of the time, ours 83%.

**Numbers to remember:** check at 2.5 m, finish at 1.2 m · 25% vs 83% · 12 episodes each · 83 vs 245 steps in the video pair.

**What you'll see:** press V and both videos start together. Left (paper's rule) plays at 2×, right (ours) at 1×.

*Left, paper's rule:*
- Never a magenta ★ or red ×: the paper's rule doesn't pick candidates, it asks about the whole image whenever something relevant is within 2.5 m. Stars are only yellow and green.
- **Magenta dots** appear in the graph strip at ~1.5 s, ~3 s and ~7–9 s: five questions, all below the dashed 0.5 line (P(yes) 0.12–0.35), so it keeps going.
- **~10 s (step 244):** a dot jumps to 0.97, far above the line → `TASK COMPLETE` where it stands. The white distance line ends around 3.5 m, above the 2 m success limit. A green band shows the TV is in view: right object, too far away to count.
- The LLaVA panel has **no magenta box**: it was asked about the whole image.

*Right, ours (finishes first, ~7 s):*
- **~5.3 s (step 64):** the cyan line spikes, a green band starts (the TV really is in view), and a **magenta ★** appears on the map 0.13 m from the real TV's **cyan ◆**.
- It walks to 2.5 m and turns to face it (`approaching candidate` → `facing candidate`).
- **~6 s (steps 72–73):** two magenta dots, 0.68 and 0.76, both above the line. The LLaVA panel shows the **magenta crop box** around the TV. Status `LLaVA look 1/2` → `confirmed: going to it`; the ★ turns **green**.
- The white line drops as it drives in; `TASK COMPLETE` 1.6 m from the TV, 83 steps against the paper's 245.

What to point at: the two graph strips. Ours: one cyan spike, a green band, two dots above the line, done. The paper's: many dots below the line, then one lucky one above it, far from the TV.

## 9. Round 5 results: both parts matter; map reuse saves steps; problems fixed  (0:40)

### Say

**[6:10–6:50]** Is it the contrast trick or the crop doing the work? Both. Take away contrastive CLIP and we drop to 58 percent; take away the crop and it's 75. Add simulated sensor noise and we still get 83 and 92. Reusing one map across tasks saves about half the steps. And the paper's memory-saving compression keeps only about a third of CLIP's labelling accuracy. We hit four problems this round: a crash, wrong labels from Habitat, duplicate starts, a missed plant. All fixed and re-scored. But remember, we designed the rule in this apartment, so it's not the fair test yet.
*(102 words)*

### Understand it

**The one point:** both parts of our rule matter, it holds up under sensor noise, and reusing one map saves steps. Keep in mind this is the apartment we designed the rule in.

**Walk through it (top left, the table):** an ablation removes one part and re-runs. Without contrastive CLIP we drop from 83% to 58%; without the crop check, to 75%. So both parts help, and contrastive CLIP helps most. Then noise: we made the depth noisier with distance, like a real stereo camera, and let the position drift each step. Ours still gets 83% and 92%, so it isn't relying on a perfect simulator.

**Top right, map reuse:** ATLAS is meant to keep its map between tasks. We ran TV, then plant, then table on one growing map, versus each task from scratch. Same success, and the later tasks needed 74 steps instead of 159, about half. Only 2 starts, so treat it as an indication.

**Bottom left, segmentation:** this is the paper's own kind of map test, on labelled frames from the Matterport house. Label every pixel by its best-matching word and measure overlap with the true labels (mIoU). Full CLIP features: 0.16. The paper's 24-number compression: 0.05, so the compression throws away about two-thirds of the accuracy. Our refit gets some back (0.07 at 24 numbers, 0.11 at 48).

**Bottom right, problems:** say these plainly, it builds trust. One crash killed 38 episodes, so now each episode runs on its own and can resume. Habitat's object boxes for the Matterport house were wrong; we rebuilt them from the 3D geometry. Two random seeds gave the same start. Our labels missed a plant. Every fix was applied to both rules and everything was re-scored.

**If someone asks:** *"So is 83% your result?"* It's the design house, so it's optimistic. The fair tests are the next three slides.

**The chart (top right), read it like this:** two panels, the same three tasks done in order: TV, then plant, then dining table. Grey = each task from scratch with an empty map; blue = all three on one map that keeps growing.
- **TV:** about the same (78 vs 74 steps), as expected: the first task has no earlier map either way.
- **Plant:** reuse is actually *worse* here (76 vs 57 steps, 5.5 vs 1.0 m). Say it plainly: reuse doesn't help every task; here it cost steps (we didn't dig into why).
- **Dining table:** the big win, 72 vs 261 steps (6.1 vs 12.6 m), because the table was already in the map from the earlier tasks.
- The caption's "74 vs 159 steps" is the average over the later tasks (plant and table). Only 2 starts, so it's an indication, not a proven effect.

**The tables:** top left, one row per version of the rule, all on the same 12 episodes. Bottom left, segmentation: higher mIoU = a more accurate per-pixel labelling from the map's language features.

## 10. Round 6: unseen house 44% → 61%; a 14× bigger LLaVA doesn't help  (0:45)

### Say

**[6:50–7:35]** This is the fair test: a Matterport house we never touched while designing anything. **Press V.** Find the toilet. The paper's rule finishes its opening spin, hears one yes, and stops, with no toilet in sight. Ours keeps looking and finds it. Over 18 runs: 44 percent versus 61. We also wondered if the small LLaVA was the weak link, so we gave a model fourteen times bigger the exact same 410 questions. It did no better. Live, it made exactly the same decisions, until it ran out of GPU memory. The problem isn't who answers. It's what we ask.
*(101 words)*

### Understand it

**The one point:** in a house we never touched while designing, ours still wins (44% → 61%), and a 14× bigger LLaVA doesn't help. The problem is what we ask, not who answers.

**Walk through it (videos):** this is a real scanned Matterport house we never looked at while building the rule. Task: find the toilet. The paper's rule finishes its opening spin, asks once, gets a 0.59 "yes" on an image with no toilet in it, and stops. Ours keeps searching and finds the toilet at step 220.

**Walk through it (cards):** 18 runs per rule: 6 targets times 3 different starts. Success goes from 44% to 61%, and false stops from 56% to 39%. Per target, ours wins on toilet and sink (0% to 67%), ties on TV, chair and bed, and loses on sofa; the next slide explains the sofa. SPL is about equal, because ours keeps searching after rejecting a candidate, which costs steps.

Then the bigger-model question. The paper uses the small 0.5-billion-parameter LLaVA, so maybe the checker is the weak link? We took every one of the 410 questions we'd logged and asked them again to the 7-billion version, on identical images. To compare them we use AUC: pick one right candidate and one wrong one; how often does the model give the right one the higher "yes"? 0.5 is a coin flip, 1.0 is perfect. Small: 0.75. Big: 0.76. No real difference; both say yes to about 55% of wrong candidates. We also ran the 7B model live: in the 8 episodes before it ran out of GPU memory, every decision was identical.

So the gain comes from what we ask about (which candidate CLIP picks, and what's in the crop), not from a bigger model.

**Numbers to remember:** 18 runs · 44% → 61% · toilet and sink 0% → 67% · 410 questions · AUC 0.75 vs 0.76 · replay over 54 episodes: 45 identical.

**If someone asks:** *"Is 44 vs 61 significant on its own?"* No; with 18 pairs it isn't (after the sofa fix the difference is +17, p = 0.45). That's exactly why Round 7 added more houses.

**What you'll see:** both videos start together on V. Left (paper's rule) at 1×, right (ours) at 1.5×. The house is new, so both start with an empty map and the opening turn.

*Left, paper's rule (over in ~3 s):*
- **0–3 s:** the 360° turn.
- **~3 s (step 36), its very first chance to ask:** one magenta dot at 0.59, just above the dashed line → `TASK COMPLETE`. No green band in the strip: the toilet was never in view. The real toilet's cyan ◆ is 3.4 m away on the map. Pause here; it's the clearest failure in the talk.

*Right, ours (~13 s):*
- **0–12 s:** keeps exploring (yellow and green stars). No false stops.
- **~12.2 s (step 220):** cyan spike plus green band: the toilet is in view. A magenta ★ appears 0.3 m from the cyan ◆.
- **~12.3 s (steps 221–222):** two dots, 0.87 and 0.71, above the line; the crop box is on the toilet in the LLaVA panel; the ★ turns green; it drives in and ends `TASK COMPLETE` 1.5 m away.
- Note the difference in length: ours searched much longer (233 steps vs 37). That's why SPL in this house is equal even though success is higher.

## 11. Round 7: is the gain real? Sofa diagnosis + two more labelled houses  (0:45)

### Say

**[7:35–8:20]** Round 7: is this real, or did we get lucky in one house? First, the sofa we kept missing. In one case both rules stopped right next to this sectional, which the dataset calls a chair. Fix the label for both, and it's 50 versus 67. The other misses were real: ours thought these armchairs were a sofa. Then we added two more houses, ReplicaCAD, where every object's position is exact, and we locked the targets before running anything. **Press V.** The paper's rule stops by a lamp; ours walks to the sofa. 44 versus 89, and 11 versus 56. One catch: this wall monitor fools both rules into thinking it's a TV.
*(114 words)*

### Understand it

**The one point:** we checked whether the gain is real: explained the sofa failures honestly, then tested two more labelled houses, with ours far ahead in both.

**Walk through it (sofa, bottom pictures):** the sofa losses had two different causes. In one start, both rules stopped next to this L-shaped sofa, and the dataset labels it "chair". That's a label error, so we relabelled it and re-scored **both** rules: the house becomes 50% versus 67%. In the other two starts, ours accepted this group of white armchairs as a sofa. That's a real mistake by our rule, and we keep it as one.

**Walk through it (new houses):** one house with 18 runs is too small to be sure, so we added ReplicaCAD: an artist-made copy of a real apartment where every piece of furniture is a named object at an exact position, so the labels can't be wrong. We used two furniture layouts. Before running anything we fixed the targets (TV, sofa, chair, plant, table, bike) and the rule that the desk monitor doesn't count as a TV. The agent itself was unchanged.

Play the videos: the paper's rule stops near a lamp and a table with no sofa in view; ours confirms the sofa and stops a metre from it. Results: 44% versus 89% in layout A, 11% versus 56% in layout B.

The catch: this wall-mounted monitor fooled both rules into calling it a TV. If you count it as a TV, both rules gain 4 successes, so the comparison doesn't change.

**Numbers to remember:** MP3D after the fix 50% vs 67% · ReplicaCAD A 44% vs 89% · B 11% vs 56%.

**If someone asks:** *"Isn't relabelling convenient for you?"* It was applied to both rules, the paper's rule gained from it too, and it's logged with images. The armchair failure we left as a failure.

**What you'll see:** both play at 1.5× and start together. ReplicaCAD looks cleaner and brighter than the scanned houses because it's an artist-made model, not a scan.

*Left, paper's rule:*
- **0–15 s:** explores; magenta dots appear in the strip, all below the line.
- **~15.8 s (step 284):** a dot at 0.99 → `TASK COMPLETE`, next to lamps and a table. No green band: the sofa isn't in view, and its cyan ◆ is 3.6 m away.

*Right, ours:*
- Passes the same lamp-and-table corner without stopping.
- **~15.6 s (step 280):** a magenta ★ appears right on the sofa's cyan ◆ (0.0 m).
- **~16.3 s (steps 293–294):** two dots at 0.96, crop box on the sofa, ★ turns green, drives in: `TASK COMPLETE` 1.0 m from the sofa.

**The three small pictures (bottom right), each a camera view:**
- **"MP3D 'chair' = sofa":** an L-shaped sofa with cushions under a painting, labelled "chair" in the dataset. A label error; fixed for both rules.
- **"Armchairs → 'sofa'":** white lounge armchairs our rule accepted as a sofa. A real mistake by our rule.
- **"Monitor → 'TV'":** a wall-mounted desk monitor both rules accepted as a TV.

## 12. Our stop rule beats the paper's in every house: +35 points on unseen houses  (0:35)

### Say

**[8:20–8:55]** Put it all together. Each row is ours minus the paper's rule, on the same episodes. We're ahead in every house. Across the three we never tuned on, that's 35 points, somewhere between 18 and 51. In the 25 runs where the two rules disagreed, we were right 22 times. By chance, that's about two in ten thousand. So our stop rule beats theirs. What we can't say yet is how the whole system stacks up against other published navigators.
*(81 words)*

### Understand it

**The one point:** across the three houses we never tuned on, our stop rule beats the paper's by 35 points, and that's very unlikely to be chance.

**Walk through it (chart):** each row is ours minus the paper's rule, on the same episodes. The dot is the difference in success rate; the line is its 95% range. Every row is to the right of zero: ours is ahead in every house. The bottom row combines the three unseen houses: +35 points, with a range from +18 to +51. The apartment is shown, but it's excluded from "unseen" because we designed the rule there.

**How we got the range:** we resample the starting positions many times and see how much the difference moves (a bootstrap). We resample starts, not single episodes, because episodes from the same start aren't independent; starts closer than 1 m count as one.

**Walk through it (the test):** only the episodes where the two rules disagree tell you which is better. Across the unseen houses there were 25 disagreements, and ours was the right one in 22. If both rules were equally good, a 22-to-3 split would happen about 2 times in 10,000. That's the p = 0.0002 (an exact McNemar test).

**What it doesn't say:** we've shown our stop rule beats the paper's stop rule inside the same system. We haven't shown how the whole system compares with other published navigators. That needs the standard benchmark (slide 14).

**Numbers to remember:** +35 points [+18, +51] · 54 paired episodes · 22 of 25 disagreements · p = 0.0002.

**The chart, read it like this:** each row is one house (or a group). The dot is how many percentage points more often ours succeeded than the paper's rule, on the same episodes. The horizontal line is the 95% range. The vertical line at 0% means "no difference": if a row's line crosses it, that house alone proves nothing.
- **Apartment:** +58%, range +23 to +92. Big, but it's the design house, so not a fair test.
- **MP3D (unseen):** +17%, range −11 to +44. **This line crosses zero**: on its own this house isn't conclusive (p = 0.45). Say it openly; it's why we added more houses.
- **ReplicaCAD A and B (unseen):** +44% each, both clear of zero.
- **All unseen houses (diamond):** +35%, range +18 to +51, p < 0.001 (exactly 0.0002). The headline number.
- **All houses (diamond):** +39%, apartment included. Shown for completeness; not the claim.
- The text on the right repeats each number with its range, p-value and n (paired episodes: 12 in the apartment, 18 per unseen house, 54 unseen in total, 66 overall).

**The table:** the plain success rates behind each dot; the dot is "Ours" minus "Paper".

## 13. On ATLAS's own metric: less direct successes, but far more of them  (0:35)

### Say

**[8:55–9:30]** One more check, on the paper's own terms. ATLAS reports a competitive ratio: the shortest path divided by the path the robot drove. On their robot it's 0.59. In the unseen houses, our successful runs score about 0.45. That's lower because ours keeps searching after it rejects a wrong candidate, and every rejection costs path. The paper's rule scores higher, but count the dots: half its wins started right next to the target. The ratio says how direct a success was. It can't say whether the robot stopped at the right thing, and that's exactly where the paper's rule breaks.
*(101 words)*

### Understand it

**The one point:** on the paper's own navigation metric our successful runs are a bit less direct than ATLAS's robot, but that metric can't see wrong stops, which is where the paper's rule fails.

**What the metric is:** the *competitive ratio* is ATLAS's headline number (paper Table 3): the shortest possible path to the goal divided by the path the robot actually drove. 1.0 means it drove straight there; 0.5 means it drove twice as far as needed. Their real robot averages about 0.59 over six runs. We computed it from the logged paths of every Part 1 episode, no new runs (`scripts/part1_summary.py`). Like the paper, we average it only over successful runs.

**Walk through the figure:** one dot per successful episode, orange = paper's rule, blue = ours, black bar = mean, dashed line = the paper's 0.59. Under each group, "k of n": k successful runs have a ratio, the other n − k started already within reach of the target, so there was no path to measure.

**Numbers:** unseen houses, ours 0.44 (MP3D), 0.48 and 0.46 (ReplicaCAD); paper's rule 0.75, 0.67, 0.69, but on only 3, 6 and 2 runs. Half of the paper's rule's 22 successes (11) needed no driving at all; in the apartment, all 3 (log A58).

**Why ours is lower:** our rule rejects wrong candidates and keeps searching; every rejection adds path. The paper's rule wins only when the first thing it sees is right, which makes the few wins look direct.

**Likely question:** "So is the paper's rule more efficient?" Only on the runs it gets right. Counting all runs, SPL (which charges 0 for a failure) is about equal in MP3D (ours 0.24, paper 0.25) and better for ours in both ReplicaCAD layouts (0.42 vs 0.32, 0.25 vs 0.08).

## 14. What these results do not show yet  (0:25)

### Say

**[9:30–9:55]** Now the honest part. Three new houses isn't many, and two of them are the same apartment with the furniture moved. Every house has its own traps, so we need a lot more. Our agent gets the floor plan for free. Our scoring is our own, not the standard benchmark. And look-alikes still fool both rules.
*(57 words)*

### Understand it

**The one point:** here's exactly what we can't claim yet.

**Walk through it:**

**Few houses.** Three unseen houses, and two are the same apartment with the furniture moved. Each house has its own traps (the monitor only exists in ReplicaCAD, the armchairs only in Matterport), so a few houses can't stand for "houses in general".

**Privileged navigation.** The agent knows the walkable floor from the start; the real robot didn't. It makes navigation easier, though it affects both rules equally.

**Our own task and scoring.** 2 m success radius, 400 steps, our chosen targets. The standard benchmark uses 1 m and 500 steps, so we can't put our numbers next to published navigators yet.

**"Paper's rule" was our reading of it.** In Part 1 the baseline used ATLAS's check with four settings we chose ourselves: relevance cut-off 0.6 instead of 0.7, 2.5 m instead of 6 m, checked every 2nd map instead of every 11th frame, and our own question wording (log A78). We found this when comparing against the released code. Part 2's official benchmark uses their `check_termination` exactly, and the gap there (+18 and +15 points) is the one to quote.

**Right card, quickly:** the rule was designed in the apartment, so only the other houses are a fair test. Labels were corrected three times, always for both rules and all logged. Look-alikes still fool both rules: armchairs as a sofa, the monitor as a TV. Positions come straight from the simulator (noise was only simulated), and we only test indoors, not the paper's kilometre-scale outdoor runs.

**New at the wrap-up:** our shortest path is an approximation (log A57): when the 2 m zone around an object can be entered from another side, it comes out too long, so 9 of 47 competitive ratios hit the 1.0 cap. It affects both rules; Part 2 computes it exactly.

## 15. Part 1 as a journey: each round's answer raised the next question  (0:35)

### Say

**[9:55–10:30]** So here's the whole journey. Each round answered one question, and its answer raised the next one. We ported it, and the first find was luck. Demanding more made it never stop. Checking up close worked, but we couldn't score it without ground truth. With ground truth, our rule won at home, held in an unseen house, and across three unseen houses the gain is real. What's left, look-alikes and the free floor plan, we've written down as limits, not loose ends. That closes Part 1.
*(87 words)*

### Understand it

**The one point:** Part 1 is closed: every round answered one question, and every loose end has a verdict.

**Walk through it:** read the right-hand column top to bottom; it's the story. Each answer created the next question: the lucky first find made us test the stop; testing it showed CLIP's false alarms; checking up close needed ground truth; ground truth let us compare rules; the design house needed an unseen house; one unseen house needed statistics and more houses; and the paper's own metric closed it.

**Verdicts:** look-alikes and the free floor plan are measured limitations, not open questions. The 7B crash was answered by the counterfactual (45 of 54 decisions identical). Full Matterport3D isn't needed because the paper doesn't use it; HM3D, which it does use, replaces it.

**Where it's written down:** `docs/rounds.md`, "Part 1 summary", has the final table, the verdicts and where every metric comes from. Git tag `part1-final` freezes the code and numbers.

## 16. From fixing ATLAS to extending it: tasks its authors say it can't do  (0:35)

### Say

**[10:30–11:05]** Part 1 made ATLAS's stop reliable, but that's still fixing the paper. Part 2 asks it to do something it can't. The authors say it themselves: find a bench works, find a place to rest doesn't, because the compressed features can't hold abstract ideas. And they never tried showing the user rendered views of candidate places before driving. We'll test both on HM3D, the dataset the paper itself uses, starting with the same scene, measured with the paper's own metric, and with Part 1's stop rule as the checker. Here is what happened.
*(94 words)*

### Understand it

**The one point:** Part 1 fixed ATLAS; Part 2 extends it to tasks its authors say it can't do.

**Why this is the next step, not another fix:** the paper's own limitations section (VI.C) says concrete tasks like "find a bench" work, but abstract ones like "find a place to rest" don't, because ATLAS squeezes CLIP's features into 24 numbers that can't hold abstract ideas. The authors propose breaking tasks down with an LLM as future work. On p. 13 they also say rendering views of relevant places from the map, to clarify a task with the user, was "not investigated". Both are capabilities, not fixes.

**How it links to Part 1:** Part 1's stop rule becomes the checker of whatever the robot finds; the ground-truth pipeline, statistics, the competitive ratio and the 3-panel videos carry over.

**Why HM3D:** it is the dataset the paper itself uses in simulation (scene 00824, Table 6), it has object labels for many real houses, and the downloads are available. We start with the paper's scene.

**Rules we set ourselves:** the abstract tasks and which objects count as valid are fixed before any run; the paper's metrics come first, and every metric's source is written down.

Then move straight to what happened (slides 17 onward). Every problem and fix is a numbered entry (A1–A65) in `docs/engineering_log.md`.

## 17. Reproducing ATLAS: collision check reproduced, memory not on the paper's own camera path, the rest not comparable  (0:45)

### Say

**[11:05–11:50]** Before building anything new, we checked whether ATLAS's own numbers hold in our port. We used the paper's house, its compression model and its settings. Memory first: with two-metre submaps the map needs 7 GB at its peak, with five-metre submaps 7.7, without submaps 10.7. The paper reports 9.7, 12.5 and 16.3. The ordering and the roughly 1.5 times gap are the same, but the gigabytes are about 30 percent lower, so we count this as partial. On the paper's own camera path, from HOV-SG, it does not reproduce, even at the paper's 10-metre map radius: without submaps the map stops growing, so the savings disappear. The collision check grows linearly with the number of Gaussians and passes one second at ten million, as in their Figure 15, and the collision radius from their Equation 4 comes out at 5.1 metres against their 5. Several things are not comparable: render quality, because the paper only reports it outdoors; time per frame, because our GPU differs; and 3D segmentation, 0.02 against their 0.15, because HM3D has 68 fine classes and ScanNet needs a licence. Finally, the r-star cut-off that is supposed to speed up the collision check doesn't on a GPU: finding the nearby Gaussians already touches all of them.
*(210 words)*

### Understand it

**The one point:** before building anything new, we checked whether the paper's own numbers hold in our port. The trends that are about the robot's hardware (memory, collision-check time) do; the segmentation score does not transfer, for reasons we can name.

**How:** the paper's house (00824, the scene of its Table 6), the paper's own 24-number compression model, every frame mapped (the released code's setting), and a fixed camera path that covers the house (1,063 frames). The same path is mapped three times: with 2 m submaps, 5 m submaps and none.

**Memory (Table 6):** 7.0 / 7.7 / 10.7 GB at the peak, against the paper's 9.7 / 12.5 / 16.3. The order is the same, and the gap between "no submaps" and "2 m" is 1.54× for us and 1.69× in the paper. The absolute numbers differ because the paper's camera path isn't published. All of them fit the robot's 20 GB card. The right plot shows why submaps help: without them all 1.8 million Gaussians stay on the GPU, with them at most 1.2 million.

**Render quality:** images rendered from the map, compared with the camera, reach PSNR 22.8 and SSIM 0.79 (the paper reports 20.7 and 0.80 outdoors). Depth error is 0.12 m (paper 0.33 m outdoors; indoor depth is easier).

**Collision check (Fig. 15):** the time grows linearly with the number of Gaussians and passes 1 s at 10 million, as in the paper. **New:** the paper's r* cut-off ("only check Gaussians close to the path") does not make it faster on a GPU, because finding the close ones already touches every Gaussian. It would need a spatial index.

**Not reproduced:** 3D segmentation mIoU is 0.02 against the paper's 0.15, because HM3D labels 68 fine classes and ScanNet (the paper's dataset) needs a licence we don't have. The same weakness shows up in region search: "sofa", "bed" and "dining table" all retrieve the same bedroom, which is why our stop rule lets LLaVA decide. Tables 3 and 5 need the real robot.

## 18. ATLAS component by component: their code, two additions, three settings that differ  (0:30)

### Say

**[11:50–12:20]** Before trusting any of these numbers: how close is our port to ATLAS? We went through their released code component by component. Mapping, the language features, the planners and the stop check are their code; the stop check is copied exactly, even the sentence it asks LLaVA, grammar included. Three settings differ and are on the slide: the local map radius is 6 metres instead of 10, the planner's relevance thresholds are ours, and it replans a bit more often. All three are shared by both stop rules. Two things are added, because the paper doesn't have them and the benchmark needs them: exploration, using the classic frontier method, and a final approach to the object, because the official rule needs the robot within about a metre. Everything the paper leaves unstated, we decided from their code, the robot's spec sheet or the literature, and wrote down before seeing results.
*(151 words)*

### Understand it

**The one point:** every part of the robot in our port is ATLAS's own code or the paper's stated values, except two additions we name: exploration and the final approach.

**How to read the table:** the left column is what ATLAS does (paper or released code), the middle is what we run, the right says whether it matches. Mapping (Gaussian splatting, 2 m submaps), language features (CLIP-DINOiser, the released 24-number PCA), the planner code (topological graph and ATLAS's chance-constrained planner, ported), and the stop check (LLaVA-OneVision 0.5B in 4-bit, the exact question and thresholds from `check_termination`) are theirs.

**Three settings differ (found in the final audit, A85):** the local map radius is 6 m in all navigation runs, not the paper's 10 m (only the Table 6 rerun used 10 m); the thresholds for which regions become planner nodes are 0.3 / 0.5 (code defaults 0.5 / 0.7, their launch file 0 / 0); the discrete planner runs about every 2 s instead of every 5 s. All three apply to both stop rules equally, so the comparison on the next slide is unaffected; the absolute success rates could shift a little.

**The two additions and why:** ATLAS has no exploration (the frontier call is commented out in their released loop), so in a house where the target isn't in view the robot would only move between places already in its map and never go looking; with ATLAS's planner we added the textbook method, driving to the nearest edge of the known map (Yamauchi 1997, the same idea VLFM uses). The Habitat-follower arm explores by sampling Habitat's navigation mesh, which knows the whole house: privileged, but the same for both stop rules. ATLAS also stops wherever its check says yes; the official benchmark only counts a stop within about a metre of the object, so our rule drives up to 0.7 m first (Batra et al. 2020 define that success radius).

**Why this slide exists:** so that the next slide's comparison is "ATLAS's stop check vs ours" and nothing else. Same mapper, same planner, same explorer, same episodes; only the stop rule changes.

## 19. Official HM3D ObjectNav: ATLAS's own stop check 12%, ours 29% on the same 96 episodes  (0:40)

### Say

**[12:20–13:00]** Then the standard benchmark, so nobody has to trust our own scoring. Official HM3D ObjectNav episodes: the official starts, the official goal objects, 500 steps, and success only if the robot calls stop within ten centimetres of a goal view point. The paper's rule is ATLAS's own stop check, copied exactly from their code. With Habitat's path follower, eight houses, 96 episodes each: the paper's rule succeeds 12 percent of the time, ours 29. Same episodes, plus 18 points, never worse in any house, p of two in a thousand. That matches CLOSER, from Wu and colleagues this year: on a different navigator, VLFM, the stop decision causes over 90 percent of failures on this same benchmark. With ATLAS's own planner the gap is the same: 5% against 20%, plus 15 points. ATLAS has no exploration of its own; the one we added still gives up early in some runs, which hurts both rules equally.
*(156 words)*

### Understand it

**The one point:** on the official benchmark, scored by its own success rule, ATLAS's stop check is the weak link: our check more than doubles success on the same episodes.

**The benchmark:** HM3D ObjectNav v2, the standard test for "go find a bed". Official start positions and goal objects, 500 steps, and success only if the robot calls stop within 0.1 m of one of the object's official view points (a ring of standing spots around it). We used the 8 single-floor validation houses, 12 episodes each, and ran both stop rules on every episode, so each episode is a paired comparison.

**Two motion layers:** the left pair of bars uses Habitat's path follower (final); the right pair uses ATLAS's own planner with our added exploration.Both arms are complete (8 houses, 96 episodes each).

**How to read the statistics:** "+18 pts [+5, +32]" is ours minus the paper's success rate, with a 95% interval from resampling whole houses (so one lucky house can't carry it). McNemar's test counts only the episodes where the two rules disagree: ours won 23, lost 6, which happens by chance about 2 times in 1,000.

**Why absolute rates are low:** the 0.1 m rule is strict. About a third of our stops land within a metre of a view point but not within 0.1 m; Part 1's 2 m rule would have counted those. The ranking of the two rules is the same under both rules.

**Independent support:** CLOSER (Wu et al. 2026, arXiv:2610.28476) found the same on a different kind of navigator: on VLFM, the stop decision causes over 90% of failures on HM3D v2 (their Sec. IV-C). VLFM uses a 2D value map; ATLAS a 3D Gaussian map. Same bottleneck in both.

**The honest caveat:** with ATLAS's planner, our added exploration still gives up early in some runs with part of the house unseen (limitation L13). That hurts both stop rules equally, so the comparison stays fair, but those success rates understate what ATLAS plus a better explorer would do.

## 20. Eight abstract tasks on the paper's own house, answers fixed before any run  (0:40)

### Say

**[13:00–13:40]** First the paper's own house, 00824, before anything new. With the concrete word, sofa, sink, toilet, our Part 1 rule wins again, by 44 points, more than in Part 1. Then we wrote down eight abstract tasks, each a place to do something, with every accepted object picked by its ID in the house's labels. All of that was fixed before a single abstract run, together with three predictions. The first one says our own Part 1 fix will hurt: its look-alike list contains bed and sofa, which are exactly the answers for 'place to rest'.
*(97 words)*

### Understand it

**The one point:** before testing anything new, we checked the port still works in the paper's own house, and we fixed the abstract tasks and their right answers in writing before any run.

**Step 1 (concrete words, 00824):** six objects (sofa, bed, toilet, sink, refrigerator, dining table), 3 starts, both rules. Ours 61% vs the paper's 17%, +44 points, p = 0.008, an even bigger gap than in Part 1. The paper's rule mostly said "found" with the object on screen but 2–6 m away.

**Why freeze the list first:** if the answers were chosen after seeing runs, any number could be tuned. So each task's accepted objects are listed by their HM3D object ID in `data/tasks/00824-Dd4bFSTQ8gi_abstract.json`, with the reason for the borderline calls (the kitchen counter is not a family dining table; a plain chair is not a place to rest).

**The prediction that mattered:** in Part 1 we made CLIP compare the target word against a list of look-alikes ("is this a TV, or a monitor, a picture, a sofa ...?"). For "place to rest", that look-alike list contains bed and sofa, which are the answers. We wrote down before running that this would make the right objects go dark.

**Reachability:** a CPU check confirmed every accepted object is within 0.42 m of walkable floor and reachable from every start, so a failure can't be blamed on an impossible task.

## 21. Abstract wording costs our agent 50 points, and our own fix hides the answers  (0:45)

### Say

**[13:40–14:25]** Then the unchanged agent on the abstract tasks. The paper's rule gets four of twenty-four, but all four started right next to an answer; from the other nineteen starts, zero. Ours drops from 61 to 11 percent on the same starts: just saying 'place to wash your hands' instead of 'sink' costs 50 points. And prediction one came true. Look at the video: couches and beds are in view, the green band at the bottom, but the heatmap stays dark blue, LLaVA is never asked, and it runs out of steps. Our look-alike list was pushing the answers into the 'not this' column. The paper names this limit; this is its first measurement.
*(114 words)*

### Understand it

**The one point:** abstract wording breaks both agents, and the failure of ours is caused by our own Part 1 fix.

**Paper's rule:** 4 of 24 successes, but all four started right next to an answer (shortest walk under 0.5 m). From the other 19 starts it found nothing: it says "yes, found" at roughly the right kind of room. **This is the first measurement of a limitation the paper only states.**

**Ours:** from the same starts, the concrete word worked 61% of the time and the abstract phrase 11%. That 50-point drop is statistically clear (p = 0.004; 9 episodes lost, none gained).

**What the video shows:** the green bands in the graph mean an answer (a bed or couch) is in view; the CLIP heatmap stays dark blue the whole time, LLaVA is never asked, and it runs out of steps. CLIP's average score on visible answers for "rest" was 0.013 for ours, against 0.42 for plain CLIP and 0.69 when ours is simply asked for "sofa".

**Why it matters:** it is a design assumption breaking (the task names one object), not a bug, and it tells us exactly what the fix must do: give CLIP object words, and keep those words out of the look-alike list.

## 22. LLM words: ours 4 → 9 of 24, the paper's rule stays at 4  (0:50)

### Say

**[14:25–15:15]** So we did what the paper suggests and let a language model break the task down, once, before any run, seeing only the phrase. The 7-billion-parameter model turns 'place to rest' into bed, couch, chair, ottoman. CLIP scores those words, the look-alike list drops anything that means the same, and LLaVA is asked about the objects. Same start as before: now the couch lights up and it succeeds. Over all 24: ours goes from 4 to 9, and closes 89 percent of the gap back to the concrete words. The paper's rule gets exactly the same four as before: its heatmap improves too, but it still stops on the first yes, so better words can't help it. That's the second time the stop rule turns out to be the bottleneck.
*(131 words)*

### Understand it

**The one point:** letting an LLM turn the phrase into object words recovers most of what abstract wording cost, but only for our stop rule.

**The method, three changes:** (1) the language half of LLaVA-OneVision 7B, seeing only the phrase, lists up to 4 household objects, once, before any run (`data/tasks/00824-Dd4bFSTQ8gi_decomposed.json`, raw output kept); (2) CLIP scores each word and the scores are summed into the single "task" column ATLAS reads everywhere, so the map, regions and planner are untouched; (3) look-alikes that mean the same as a word are dropped, using CLIP's own text similarity (sofa ~ couch 0.98 is the same thing; table ~ desk 0.92 is not), cut at 0.95. LLaVA is then asked "Is there a bed, couch, chair or ottoman?".

**Result:** ours 4 → 9 of 24; on tasks with a concrete twin, 89% of the gap closed (11% → 56%, concrete 61%). The paper's rule: exactly the same 4 episodes as before. Its heatmap improved too (0.53 → 0.75), but it still stops at the first "yes", so better words can't help it.

**Honest caveat:** +21 points with p = 0.18 on 24 pairs: the direction is clear but one house is not enough, which is why we ran seven more (next slides). The 0.5B model the paper uses as its checker could not do the decomposition reliably.

## 23. What's left: wrong LLM words; imagining before driving saves nothing  (0:40)

### Say

**[15:15–15:55]** What's left is mostly the words themselves. For 'warm up on a cold evening' the model listed couch first. CLIP finds a couch, LLaVA is right that it is a couch, and the robot stops there. Six of our thirteen wrong stops are like that: the check is right, the word is wrong. We also built the paper's other idea, rendering a view of a candidate from the robot's own map before driving to it. Before spending GPU hours we measured how much it could save: zero. Every long drive ended in a correct confirmation, because candidates are usually picked within reach. So we report it as a measured negative and didn't run it.
*(115 words)*

### Understand it

**The one point:** the remaining mistakes come from the words, not the stop check; and the paper's other idea (render before driving) has nothing to save on our agent.

**Right check, wrong word:** for "warm up on a cold evening" the model listed couch first. The robot finds a couch, LLaVA correctly says it's a couch (0.93), and it stops, but only the fireplace counts. 6 of the 13 wrong stops are like this (couch, chairs for "work on a laptop", a microwave for "family meal").

**Render before driving:** we built it properly: the robot renders its own Gaussian-splat map (only what it has seen) from the spot it would check from, and asks LLaVA about that picture before walking there. Before spending GPU hours we measured the room for gain on Step 4: of 2,638 steps, 0 were spent driving to a candidate that was later rejected; every long drive ended in a correct confirmation, because candidates are usually picked within 2.5 m. A rule that skips drives could only lose true answers, so we report it as a measured negative (A65) instead of running it.

**What it would take:** ranking the words by how well they fit the task, or a check of the task itself ("is this a place to warm up?") once the object is confirmed. Left as future work.

---

Log entry numbers (A30, A47, …) refer to `docs/engineering_log.md`: one row per problem with evidence, cause, fix and status. Other sources: `docs/rounds.md`, `outputs/stats/stats.md`.
