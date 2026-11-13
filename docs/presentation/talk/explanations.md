# Explanations per slide

<!-- Merged into script.md / script.html by scripts/build_talk_script.py. One "## N" section per slide.
     Each section: the one point to land, a walk-through in plain words (read it, then tell it your own way),
     the numbers worth remembering, and answers to likely questions. -->

## 1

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

## 2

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

## 3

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

## 4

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

## 5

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

## 6

**The one point:** walking up to the candidate and checking twice from two spots makes it stop fast, but without labels we still couldn't tell whether it was right, so we added labels and a way to see what LLaVA looks at.

**Walk through it:**

Instead of asking LLaVA from wherever the agent happens to be, we make it go and look. The TV-like pixels are turned into one 3D spot using the depth image: that's the **magenta star**. The agent walks to about 1.5 m from it, turns to face it, and asks. Then it moves a little and asks again. It only stops if **both** answers are yes, from two different viewpoints. We call this the two-factor check: one lucky answer can no longer end the run. A spot that gets a "no" is crossed out in red and ignored from then on.

Play the video. It stops in 39 steps, much faster than before. Then the catch: it's standing at the **sofa**, and LLaVA was asked about the **whole** image, which had a dark rectangle further away. Maybe the TV, half hidden. Maybe not.

So we had two problems. We had no labels, so we couldn't score it. And we couldn't see what LLaVA based its "yes" on. Round 4 fixes both: hand-labelled object positions, and evidence maps that show which part of the image LLaVA's answer depends on.

**Numbers to remember:** 39 steps · checked at 1.5 m and 1.2 m · both "yes".

**If someone asks:**
- *"How is the candidate picked?"* Pixels with relevance above 0.6 covering at least 0.3% of the image; their depth gives one 3D point.
- *"What's an evidence map?"* Grey out parts of the image one at a time and watch how LLaVA's "yes" probability changes. The parts that change it most are what the answer rests on.

## 7

**The one point:** our stop rule asks about the candidate, not the whole room. It has three parts: contrastive CLIP, a crop around the candidate, and two looks.

**Walk through it (left card, three parts):**

**Part 1, contrastive CLIP.** Normally each pixel is scored "TV versus background". A lampshade beats "background" easily. We score "TV versus sofa, lamp, lampshade, painting, window, door…", so a pixel only counts if it looks more like a TV than like any of those look-alikes. The sofa's TV score drops from 0.84 to 0.04, and the real TV still keeps 0.98. Fewer wrong candidates from the start.

**Part 2, the crop.** We take the candidate's 3D point, find where it lands in the current camera image, and cut out a square around it covering about 3 metres of the scene. That's the magenta box, and it's **all LLaVA sees**. Now the question really is "is *this thing* a TV?", not "is there a TV somewhere in this room?" Instead of reading LLaVA's text answer we take the probability that it says "yes", P(yes), so we get a number rather than a coin flip.

**Part 3, two looks.** Ask twice, 10° apart, and accept if the average P(yes) is above 0.5. If the first look is below 0.3, reject right away and move on.

We also added two things to the video: a third panel with LLaVA's evidence map, and cyan diamonds showing where the real objects are. The diamonds are just for viewers; the agent doesn't see them. And we hand-labelled the apartment, so each run can be scored: success means it said "found" and ended within 2 m of a real object.

**Walk through it (middle, the grid):** why 3 metres? We measured it. Tight crop: the TV is a featureless black rectangle and LLaVA gives it 0.27. At 3 m of context the real TV scores above 0.8, while the lamp and painting stay low. That's the number we picked.

**Walk through it (right card):** first numbers: 33% success for the paper's rule, 58% for ours, and false stops fall from 67% to 25%. But call it preliminary, because we found problems. Our rule walked too close for its second look and rejected the real TV (from under 1.75 m it's a black rectangle again, P 0.20). Our scoring used object centres and an unfair shortest path. And a map-reuse bug ended one task after a single step. All fixed in Round 5.

**If someone asks:**
- *"Did you tune the 0.5 and 0.3?"* No, they're our choices. The 3 m was measured.
- *"Is 0.6 the paper's relevance threshold?"* The paper doesn't give one. Their released code uses 0.7 and asks within 6 m; our version of their rule uses 0.6 and 2.5 m. Both rules use the same 0.6, so the comparison is fair, but it isn't the published setting.

## 8

**The one point:** with the fixes, our rule wins clearly in the apartment, 25% versus 83%, and the live graph lets you see why in the video.

**Walk through it:**

Two fixes from Round 4's problems. The agent now **checks from 2.5 m and never closer**, so a TV still looks like a TV, takes its two looks, and only then walks in to 1.2 m. Without that final walk-in, a correct find 2.5 m away would be scored as a failure. And we now measure distance to the object's **footprint**, its edge on the floor, not its centre: a 2 m sofa's centre can be a metre away from where you're standing right next to it.

Teach the graph strip before playing: white line, how far the real target is; cyan, CLIP's highest relevance in view; green band, the target is actually in view; pink dots, each LLaVA answer as P(yes).

Play both videos: same start, same task, "tv". The paper's rule stops 3.5 m away; in fairness, its "yes" was on an image that did contain the TV, but 3.5 m is outside the 2 m success radius. Ours confirms and walks in, in about a third of the steps (83 versus 245).

Across the apartment: 12 episodes per rule, 4 targets times 3 starts. The paper's rule succeeds 25% of the time, ours 83%.

**Numbers to remember:** check at 2.5 m, finish at 1.2 m · 25% vs 83% · 12 episodes each · 83 vs 245 steps in the video pair.

## 9

**The one point:** both parts of our rule matter, it holds up under sensor noise, and reusing one map saves steps. Keep in mind this is the apartment we designed the rule in.

**Walk through it (top left, the table):** an ablation removes one part and re-runs. Without contrastive CLIP we drop from 83% to 58%; without the crop check, to 75%. So both parts help, and contrastive CLIP helps most. Then noise: we made the depth noisier with distance, like a real stereo camera, and let the position drift each step. Ours still gets 83% and 92%, so it isn't relying on a perfect simulator.

**Top right, map reuse:** ATLAS is meant to keep its map between tasks. We ran TV, then plant, then table on one growing map, versus each task from scratch. Same success, and the later tasks needed 74 steps instead of 159, about half. Only 2 starts, so treat it as an indication.

**Bottom left, segmentation:** this is the paper's own kind of map test, on labelled frames from the Matterport house. Label every pixel by its best-matching word and measure overlap with the true labels (mIoU). Full CLIP features: 0.16. The paper's 24-number compression: 0.05, so the compression throws away about two-thirds of the accuracy. Our refit gets some back (0.07 at 24 numbers, 0.11 at 48).

**Bottom right, problems:** say these plainly, it builds trust. One crash killed 38 episodes, so now each episode runs on its own and can resume. Habitat's object boxes for the Matterport house were wrong; we rebuilt them from the 3D geometry. Two random seeds gave the same start. Our labels missed a plant. Every fix was applied to both rules and everything was re-scored.

**If someone asks:** *"So is 83% your result?"* It's the design house, so it's optimistic. The fair tests are the next three slides.

## 10

**The one point:** in a house we never touched while designing, ours still wins (44% → 61%), and a 14× bigger LLaVA doesn't help. The problem is what we ask, not who answers.

**Walk through it (videos):** this is a real scanned Matterport house we never looked at while building the rule. Task: find the toilet. The paper's rule finishes its opening spin, asks once, gets a 0.59 "yes" on an image with no toilet in it, and stops. Ours keeps searching and finds the toilet at step 220.

**Walk through it (cards):** 18 runs per rule: 6 targets times 3 different starts. Success goes from 44% to 61%, and false stops from 56% to 39%. Per target, ours wins on toilet and sink (0% to 67%), ties on TV, chair and bed, and loses on sofa; the next slide explains the sofa. SPL is about equal, because ours keeps searching after rejecting a candidate, which costs steps.

Then the bigger-model question. The paper uses the small 0.5-billion-parameter LLaVA, so maybe the checker is the weak link? We took every one of the 410 questions we'd logged and asked them again to the 7-billion version, on identical images. To compare them we use AUC: pick one right candidate and one wrong one; how often does the model give the right one the higher "yes"? 0.5 is a coin flip, 1.0 is perfect. Small: 0.75. Big: 0.76. No real difference; both say yes to about 55% of wrong candidates. We also ran the 7B model live: in the 8 episodes before it ran out of GPU memory, every decision was identical.

So the gain comes from what we ask about (which candidate CLIP picks, and what's in the crop), not from a bigger model.

**Numbers to remember:** 18 runs · 44% → 61% · toilet and sink 0% → 67% · 410 questions · AUC 0.75 vs 0.76 · replay over 54 episodes: 45 identical.

**If someone asks:** *"Is 44 vs 61 significant on its own?"* No; with 18 pairs it isn't (after the sofa fix the difference is +17, p = 0.45). That's exactly why Round 7 added more houses.

## 11

**The one point:** we checked whether the gain is real: explained the sofa failures honestly, then tested two more labelled houses, with ours far ahead in both.

**Walk through it (sofa, bottom pictures):** the sofa losses had two different causes. In one start, both rules stopped next to this L-shaped sofa, and the dataset labels it "chair". That's a label error, so we relabelled it and re-scored **both** rules: the house becomes 50% versus 67%. In the other two starts, ours accepted this group of white armchairs as a sofa. That's a real mistake by our rule, and we keep it as one.

**Walk through it (new houses):** one house with 18 runs is too small to be sure, so we added ReplicaCAD: an artist-made copy of a real apartment where every piece of furniture is a named object at an exact position, so the labels can't be wrong. We used two furniture layouts. Before running anything we fixed the targets (TV, sofa, chair, plant, table, bike) and the rule that the desk monitor doesn't count as a TV. The agent itself was unchanged.

Play the videos: the paper's rule stops near a lamp and a table with no sofa in view; ours confirms the sofa and stops a metre from it. Results: 44% versus 89% in layout A, 11% versus 56% in layout B.

The catch: this wall-mounted monitor fooled both rules into calling it a TV. If you count it as a TV, both rules gain 4 successes, so the comparison doesn't change.

**Numbers to remember:** MP3D after the fix 50% vs 67% · ReplicaCAD A 44% vs 89% · B 11% vs 56%.

**If someone asks:** *"Isn't relabelling convenient for you?"* It was applied to both rules, the paper's rule gained from it too, and it's logged with images. The armchair failure we left as a failure.

## 12

**The one point:** across the three houses we never tuned on, our stop rule beats the paper's by 35 points, and that's very unlikely to be chance.

**Walk through it (chart):** each row is ours minus the paper's rule, on the same episodes. The dot is the difference in success rate; the line is its 95% range. Every row is to the right of zero: ours is ahead in every house. The bottom row combines the three unseen houses: +35 points, with a range from +18 to +51. The apartment is shown, but it's excluded from "unseen" because we designed the rule there.

**How we got the range:** we resample the starting positions many times and see how much the difference moves (a bootstrap). We resample starts, not single episodes, because episodes from the same start aren't independent; starts closer than 1 m count as one.

**Walk through it (the test):** only the episodes where the two rules disagree tell you which is better. Across the unseen houses there were 25 disagreements, and ours was the right one in 22. If both rules were equally good, a 22-to-3 split would happen about 2 times in 10,000. That's the p = 0.0002 (an exact McNemar test).

**What it doesn't say:** we've shown our stop rule beats the paper's stop rule inside the same system. We haven't shown how the whole system compares with other published navigators. That needs the standard benchmark (slide 14).

**Numbers to remember:** +35 points [+18, +51] · 54 paired episodes · 22 of 25 disagreements · p = 0.0002.

## 13

**The one point:** here's exactly what we can't claim yet.

**Walk through it:**

**Few houses.** Three unseen houses, and two are the same apartment with the furniture moved. Each house has its own traps (the monitor only exists in ReplicaCAD, the armchairs only in Matterport), so a few houses can't stand for "houses in general".

**Privileged navigation.** The agent knows the walkable floor from the start; the real robot didn't. It makes navigation easier, though it affects both rules equally.

**Our own task and scoring.** 2 m success radius, 400 steps, our chosen targets. The standard benchmark uses 1 m and 500 steps, so we can't put our numbers next to published navigators yet.

**Right card, quickly:** the rule was designed in the apartment, so only the other houses are a fair test. Labels were corrected three times, always for both rules and all logged. Look-alikes still fool both rules: armchairs as a sofa, the monitor as a TV. Positions come straight from the simulator (noise was only simulated), and we only test indoors, not the paper's kilometre-scale outdoor runs.

## 14

**The one point:** next, make the test standard, then scale it up on HM3D, then take away the free floor plan.

**Walk through it:**

**1. Standardize.** Adopt the ObjectNav rules everyone uses for "find an object of this type": success within 1 m, 500 steps maximum, and the agent must say stop itself. Report Success, SPL and SoftSPL. We can re-score every past episode under these rules from the logs, no new runs needed. Our numbers will drop, because 1 m is stricter than 2 m, but they become comparable with published work.

**2. HM3D.** Why we used what we used: the Matterport house is the only labelled one that's free without a licence, and ReplicaCAD has exact labels but it's one apartment, used twice. HM3D-Semantics has over 100 labelled real houses, and the official ObjectNav validation set alone covers 36 of them, with published baselines. That gives us both scale and comparability. It needs a free academic Matterport account.

**3. Remove the navigation privilege.** Plan on the agent's own obstacle map, built from its depth camera, instead of Habitat's floor plan, like the real robot does.

Close: thank them. Every problem and fix is a numbered entry (A1–A56) in `docs/engineering_log.md` if anyone wants the details.
