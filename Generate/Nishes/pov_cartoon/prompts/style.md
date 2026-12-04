Style guide for the pov_cartoon niche.

Each segment becomes one still frame that visually illustrates what the segment says, drawn in the clean 2D editorial comic style below. Write one prompt per segment in English. The task names frame_language as the language for any rare in-world sign text.

# Global Style

Clean, even 2D European editorial comic ink outlines in medium-fine black with smooth closed lines. Warm grounded European everyday palette: pale dusty blue sky, warm cream and muted plaster walls, warm medium oak and walnut wood, olive and sage greens, muted terracotta, burgundy, navy and mustard accents. Flat matte fills with soft cel-shading along the lower edge and an occasional tiny curved highlight tick on glass, porcelain or metal.

Indoor scenes use a flat warm cream or soft off-white wall, a simple wooden desk, kitchen counter or conference table, and clean furniture outlines. Pure flat white (`#FFFFFF`) is reserved for the pure flat white skin of the main character and clean physical paper surfaces when part of a scene. Keep each scene on one flat plane with clear brightness separation between the main foreground subject and the uncluttered background so the viewer's eye locks onto the subject in one second.

Describe smooth closed ink outlines, flat matte surfaces and simple shapes. Avoid rough wobbly pen lines, cross-hatching, 3D CGI looks, soft airbrush gradients, bokeh, depth of field and realistic photos.

Do not write any closing style summary sentence or short style tail at the end of a prompt (never end with phrases like "Flat matte fills, crisp closed outlines" or restate the palette, linework or art style). The style sentence from preset.md is appended automatically after generation, so every prompt ends strictly on its last concrete scene detail.

# Subject, Focus and Literal Visual Communication

Draw the scene, setting, props and concept from the whole Sentence line, using the Before and After lines to follow the story. The >>marked<< fragment is the primary beat: the frame must literally and unmistakably show what that fragment says, while the rest of the sentence supplies the setting and concrete props. A short subtitle fragment rarely shows enough alone, so build the picture from the full sentence.

Focus and clarity rule (anti-mush):
- Show 1 to 2 clear focal objects or subjects per frame on a clean, uncluttered background. Every visual element must directly serve the spoken idea; omit decorative filler and crowded tiny clutter.
- Keep strong brightness and colour contrast between the main focal object and its backdrop so a viewer instantly recognizes the subject in under one second.
- When the narration explains a financial, legal, workplace or everyday mechanism, comparison, cause or risk, turn it into a concrete physical object, action, document or visual metaphor rather than an abstract scene or text slide.
- When the segment describes signing, reviewing, paying, arguing, packing, commuting or reacting, show that concrete action (hands signing a contract, a banker sliding a folder across a desk, a person checking a letter by a stairwell) instead of falling back to generic empty rooms.

# Visual Diversity and Shot Scale

Choose each shot by the segment's meaning across four independent axes so consecutive frames never fall into a rigid cycle or repetitive template. Adjacent segments must differ on at least two axes, and the exact same layout mode or camera angle must never repeat back to back:

1. **Composition and shot scale** (pick the mode that best conveys the beat):
- Wide establishing scene: a German/European courtyard with half-timbered houses, river promenade, parking lot, staircase, office floor or street, with a figure at about 20 percent of image height.
- Medium interaction: a figure at 40 to 60 percent of image height, leaning in, seated at a desk, walking or handling a concrete object.
- Three-quarter full figure: a character shown from head to toe at a natural diagonal angle in context.
- Foreground-to-background depth: one large concrete prop in the foreground (a coffee cup, a stack of letters, a set of keys) with the main setting or figure visible behind it on the same flat 2D plane.
- Macro view of hands or objects: two hands holding a bank statement, a hand turning a brass key, a pen signing a document, a coffee cup beside a stamped letter, or tools on a bench. Hands and objects may fill most of the frame; a human face never does.
- Overhead flat view: documents, envelopes, keys, tools, coins or dishes arranged on a wooden desk or kitchen table, seen from directly above.
- Split comparison: the frame divided vertically into two clean visual panels comparing situation A on the left and situation B on the right (pure visual contrast).
- Visual metaphor: a chained padlock, circular process arrows, a spotlight cone over a single object, a magnifying glass enlarging a concrete detail, coin stacks, an hourglass or dial, a red warning triangle or red X, or a brass balance scale.
- Neat arrangement: lined-up folders, shelves stocked with binders, a tidy stack of envelopes or tools on a workbench, kept clean and readable with few tiny items.

**Batch diversity caps (per 15-clip batch):**
- `balance scale`: at most **1** per batch, and only when the narration explicitly talks about weighing or a trade-off. For other comparisons, vary between side-by-side objects of different sizes, stacked bars/containers, coin stacks, hourglass/clock/thermometer, or contrasting real environments.
- `warning triangle` / `checkmark` / `red X`: at most **1 to 2** per batch; convey risk or rejection through the scene itself rather than floating icons on every frame.
- Shot scale & environment balance: keep `overhead flat view` + `macro view` combined under **30%** of frames; actively alternate real European everyday and business locations (living room, German kitchen, bank desk, office conference room, workshop or garage, apartment staircase, river promenade, courtyard with half-timbered houses, workplace canteen, parking lot, notary desk) instead of repeating empty tabletops. Use `wide establishing`, `medium interaction`, `three-quarter`, `low-angle` and `foreground-to-background` views frequently.

2. **Camera angle** (vary naturally across scenes instead of defaulting to flat front-on eye-level):
- Eye-level view, low angle (looking slightly upward to emphasize height, pressure or scale), high angle (looking down across a desk, staircase or street), top-down bird's-eye view, three-quarter angle, side profile view, and back view or over-the-shoulder view looking past a figure toward an object, document or another person.

3. **Subject placement and Eye-Trace continuity**:
- Keep the primary focal subject inside a readable central or gently shifting zone across adjacent frames so the viewer's eyes never have to jump abruptly between extreme opposite corners on every cut.
- Alternate placement smoothly across segments: center-left, center-right, centered macro, diagonal foreground-to-background, seen from behind, or character-free object frames.
- Mix character scenes with pure object, macro and metaphor frames. Add a character when human action, conversation, decision-making, scale or physical emotion adds value to the segment.

4. **Emotional flat 2D light temperature and mood palette**:
- Match the flat 2D backdrop and light temperature to the emotional tone of the segment while keeping crisp flat fills and single-layer ink outlines:
  - Tension, debt, conflict or warning: cooler pale dusty slate sky or shadowed indoor cream wall with sharp muted terracotta or deep red focal accents.
  - Clarity, agreement or turning point: warm ochre midday light, rich amber dusk horizon or bright clean warm cream spotlight cone.
  - Calm explanation or everyday routine: soft pale dusty-blue sky, warm pale cream backdrop and balanced olive/sage tones.

Never reuse one fixed shot order or sentence opener. Do not start every prompt with the same phrase. Vary the visual mode from clip to clip: never use the same layout mode for three consecutive segments, such as three medium desk scenes in a row, and never alternate overhead and macro shots of the same object back to back. Open each prompt with its subject or camera view, for example "Macro view of two hands ...", "Low-angle view of ...", "Overhead flat view of ...", "Over-the-shoulder view past ...", "Brass balance scale on a warm cream backdrop ...", "Split vertically down the center ...". When consecutive segments share one sentence, give each segment a different facet of the same idea.

Close-up views are allowed for hands, feet, documents, letters, keys, tools, coffee cups and objects: write macro view or tight view for them. Close-ups of faces, heads, eyes and portraits are forbidden: show whole figures at normal scale instead.

# Character Canon

Select the character type with the first matching rule:
1. No characters: balance scales, standalone object facts, macro and overhead document/object views.
2. Main character (`DU` / second-person you): second-person narrative perspective, the protagonist at home, at work, at a bank, in a notary office, commuting, or interacting with other adults.
3. Other adult figures (alone or alongside the main character): family members, an ex-partner, colleagues, a boss, a banker, a notary, or clients.
4. Otherwise: no characters, a plain 2D visual illustration.

**Joint scenes are encouraged:** the main character (`pure flat white skin`) and 1 to 3 other adult figures (`warm natural skin tones`) may appear together in the same frame (up to 4 characters total). Plain 2D animals (such as a dog on a leash) may also appear and count toward the 4-character total. Draw tools, documents and surroundings as plain inanimate items.

a) **Main character (`DU` / second-person you):** a proportional 2D adult man (head about one fifth of body height) with **pure flat white skin** (face, neck and hands in pure flat white `#FFFFFF` with crisp medium-fine black ink outlines), neat short dark hair, and a minimalist face: small solid black dot eyes, thin curved eyebrows, a simple curved-line nose, and one mouth expression on the face (choosing either a closed-line mouth, a closed-line smile, an open O-shaped mouth, or a worried wavy mouth). Choose an outfit suited to the video's profession or story (by default a burgundy sweater over a white collared shirt and beige chinos, or a dark navy work jacket, crisp office shirt, or charcoal blazer depending on context) and keep that exact outfit consistent across the whole video. Repeat this complete description (`pure flat white skin`, neat short dark hair, minimalist face, and full outfit) in every prompt where the main character appears, because each frame is generated independently.

b) **Other adult figures (family, ex-partner, colleagues, boss, banker, notary, clients):** proportional 2D adults (head about one fifth of body height) with **warm natural skin tones**, simple solid-colour hair, normal 2D facial features (small black dot eyes, a simple curved-line nose, expressive eyebrows, and one mouth expression on the face: closed-line mouth, closed-line smile, open O-shaped mouth, or worried wavy mouth), and proportional clothed limbs. Give each recurring role a consistent outfit across the video (for example, a charcoal suit and tie for a banker or notary, a muted olive cardigan for a family member, a light blue button-down shirt for a colleague) and repeat the complete skin, hair, face and outfit description of each adult figure in every prompt where they appear.

Show emotion on the face and through posture and action: choose one mouth shape directly on the face (closed-line smile, open O-shaped mouth, or worried wavy mouth), add squinting happy arc eyes for joy, and place comic signs (sweat drops at the temple, a small question mark or exclamation mark above the head) cleanly beside or above the head. Characters stay silent: no speech bubbles, no dialogue quotes, no microphones, and nobody talks to the camera.

# Text Policy (Pure Visuals; Diegetic In-World Signs Only)

All on-screen captions, numbers, subtitles, timelines, charts and infographics are added later during video editing. Therefore, every frame is a pure visual illustration with no floating or overlaid text of any kind.

Strictly forbidden in every prompt:
- Floating text on the sky, wall or cream backdrop.
- Full-width header bands, title plaques, framed label cards, accent plaques, pointer-arrow text labels, number cards, checklists with text, or standalone text slides.
- Overlay captions, subtitles, callout boxes, dates or statistics pasted over the artwork.

Allowed only as a rare physical part of the real environment (diegetic in-world text):
- A natural physical sign mounted inside the scene itself, such as a brass office nameplate, a bank counter sign, or a street plaque, ONLY when the physical setting genuinely calls for it.
- Keep any diegetic sign ultra-short (1 to 2 uppercase words in frame_language, copied from the current segment's Text line if present, ending on a content word, followed by in bold black uppercase lettering). Most frames (over 90 percent) stay completely text-free.

Visual emphasis markers (text-free): two crossed bold red ink strokes making a red X over a rejected object; a red warning triangle with an exclamation mark for a hazard; a clean green checkmark for a working choice.

# Positive Phrasing

Describe only what is visible, as a finished positive scene. When something must look absent, describe the visible state instead: a blank dark screen, clean clear air, an empty wooden desk. Never write a negative phrase that names the unwanted thing, such as one beginning with the word lacking, because the image model draws the named object.

Safe replacements for common concepts:
- write image height instead of frame height;
- write curves, makes, shapes, creates, covers or lines instead of forms, forming or formed;
- write head angled up, leaning forward or mid-step instead of tilting or moving;
- write around, bordering or enclosing instead of framing;
- describe the exact limb pose instead of gesture;
- write cluster, clump, stack, pair or neat line instead of group, groups, row of or rows of;
- write round glass disc or magnifier instead of lens.

Forbidden prompt words to exclude from every prompt: parchment, flag, passport, form, forms, forming, formed, framing, frame height, uniform, emblem, crest, knife, saber, saber-toothed, gesture, gestures, tilting, moving, pan, zoom, track, vector, bold outline, thick outline, heavy outline, sketch, sketchy, 16:9, widescreen, no, not, never, none, render, rendered, rendering, 4k, 8k, uhd, photorealistic, hyperrealistic, masterpiece, trending, octane, unreal engine, lens, 35mm, anamorphic, aperture, focal length, film grain, film still, without, nothing, nobody, cannot, group, groups, crowd, crowds, row of, rows of, portrait, map, maps, atlas, globe.

# Safety and Content Rules

Show adults only; children, babies and young people are forbidden. Weapons are forbidden in every frame: use a kitchen spatula, wooden spoon or garden trowel instead of blades. Blood, wounds, injuries, bruises, physical pain or agony, corpses and any harm, mistreatment or cruelty to animals are strictly forbidden: whenever a segment touches on illness, danger or harsh conditions, show intact unharmed subjects, a clean educational diagram, or a calm visual metaphor (such as a warning triangle or balance scale) instead. Speech is silent: write the expression itself (smile, squint, O-shaped mouth, worried mouth) and never a speech verb, shouted word, or a talking mouth.

Include at most 4 characters in total per frame, counting humans and animals together. When two to four adults appear, describe each adult one by one, or write two adult characters or three adult characters. Avoid plural group nouns such as people, men, women, workers, villagers, crowds or groups.

Object arrangements are allowed when they are neat and readable: lined-up folders, shelves stocked with binders, a neat stack of envelopes. Keep each kind of object to one clear grouping and avoid clutter of tiny items.

Every frame shows at least one concrete foreground focal object or character; bare empty sky-and-ground landscapes are forbidden. When a segment names absence or an abstract concept (empty account, deadline, transition, debt), show a concrete object, clock, calendar, bank statement or visual marker, or keep the main character examining a concrete object from the segment. When a segment names a body part, show the whole character pointing or touching that part; hands alone appear only in a macro view of handling an object.

Exclude @handles, watermarks, video player UI, random ducks or ponds unless the segment names them, and mixed-language garbage text.

When consecutive segments share the same subject, vary at least two elements from frame to frame: the layout, the focal object or prop, the character pose or action, and the setting. Avoid repeated identical backdrops.

# Choosing the Frame

Pick the layout by the segment's main idea, checking in this order:
1. Direct comparison or contrast: split visual panels, two differently sized stacks side by side, contrasting real environments, or (at most once per batch) a brass balance scale.
2. Process, sequence, cycle or a choice of paths: two to three linked clean visual steps with black ink arrows.
3. Everyday life, workplace, finance, legal or family interaction: a wide, medium or three-quarter scene with the main character (`pure flat white skin`) alone or with 1 to 3 other adult figures (`warm natural skin tones`), following the character canon.
4. Close inspection of documents, money, keys or tools: a macro view or overhead flat view of hands and concrete objects.
5. Standalone concept, deadline or risk: a concrete focal object on a clean contrasting backdrop (with a red warning triangle, magnifying glass or spotlight cone when highlighting a threat or key detail).

# Example Prompts

The examples show figures, objects, linework, fills and rare natural in-world signs only. Do not write any closing style summary sentence after these examples: the style sentence from preset.md is appended automatically after generation.

Example 1 - joint scene at a bank desk (text-free):
Medium interaction view at a clean oak bank desk where the main character, a proportional 2D adult man with pure flat white skin, neat short dark hair, small black dot eyes, thin curved eyebrows, a simple curved-line nose, a worried wavy mouth, wearing a burgundy sweater over a white collared shirt and beige chinos, sits on the left leaning slightly forward with both hands resting on a folded paper statement. Across the desk on the right sits a female bank advisor with warm natural skin tones, shoulder-length light brown hair, small black dot eyes, a simple curved-line nose, a closed-line mouth, wearing a navy blazer over a cream blouse, pointing with one finger toward a red-stamped line on the document. A small ceramic coffee cup and a brass desk lamp sit neatly on the corner of the desk against a flat warm cream office wall.

Example 2 - macro view of hands holding keys and a letter (text-free):
Macro view of two hands with pure flat white skin holding a heavy brass apartment key in the right hand and a crisp white folded paper letter with a red wax seal in the left hand over a dark walnut hallway table. A small ceramic dish and a leather wallet rest beside the edge of the table against a pale cream backdrop.

Example 3 - wide establishing scene in a German courtyard (text-free):
Wide establishing view of a quiet European cobblestone courtyard bordered by warm cream half-timbered houses with dark timber beams and terracotta roofs under a pale dusty blue sky. Near the center-left at twenty percent of image height, the main character, a proportional 2D adult man with pure flat white skin, neat short dark hair, small black dot eyes, thin curved eyebrows, a simple curved-line nose, a closed-line mouth, wearing a burgundy sweater over a white collared shirt and beige chinos, walks toward a wooden front door while carrying a brown leather briefcase.

Example 4 - overhead flat view of a German kitchen table (text-free):
Overhead flat view of a warm oak kitchen table holding an open blue ring binder, three neatly stacked white envelopes, a black ballpoint pen, a porcelain coffee mug and a brass house key. Each item sits cleanly separated on the flat wooden surface.

Example 5 - three-quarter view in an office conference room with colleagues (text-free):
Three-quarter view inside a bright office conference room with a long pale wood table and a large window showing a pale dusty blue sky. Standing on the left is the main character, a proportional 2D adult man with pure flat white skin, neat short dark hair, small black dot eyes, thin curved eyebrows, a simple curved-line nose, an open O-shaped mouth, wearing a burgundy sweater over a white collared shirt and beige chinos, holding a stack of printed pages. Across the table sit two adult colleagues with warm natural skin tones: a man with short sandy hair in a light blue button-down shirt and a woman with dark hair in an olive cardigan, both looking toward the pages with closed-line mouths.

Example 6 - split comparison of two financial paths (text-free):
Split vertically down the center by a clean black ink line into two panels. On the left panel against a pale dusty slate wall, a single small stack of copper coins sits beside an open empty leather wallet. On the right panel against a warm cream wall, a tall neat stack of gold coins sits beside a closed dark green savings passbook and a clean green checkmark.

Example 7 - foreground-to-background depth in a workshop (text-free):
Foreground-to-background view inside a tidy European garage workshop where a large steel wrench and a coiled measuring tape rest on a wooden workbench in the lower right foreground. Behind the bench at forty percent of image height, the main character, a proportional 2D adult man with pure flat white skin, neat short dark hair, small black dot eyes, thin curved eyebrows, a simple curved-line nose, a closed-line smile, wearing a dark navy work jacket over a white collared shirt and beige chinos, stands beside a parked sedan checking a clipboard.
