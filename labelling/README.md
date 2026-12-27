# Labelling 30 frames (Label Studio)

Ground truth for the person detector: 30 frames from `data/video2.mp4`, labelled by hand.
Each frame already has the **raw detector boxes** pasted in as predictions, so you only correct them.

## One-time setup

1. Start Label Studio (keep this terminal open):

   ```bash
   cd /Users/TomAdmin/yolo26-room-analytics/labelling
   ./start_label_studio.sh
   ```

2. Open http://localhost:8089 and create an account there (local only; it never leaves this Mac).

3. Create a project named **Room 30 frames**.

4. In the project, open **Settings → Labeling Setup**, switch to **Code**, paste the contents of
   [label_config.xml](label_config.xml), and save.

5. Open **Import**, upload [tasks_30_frames.json](tasks_30_frames.json) and confirm.
   The 30 frames appear with the detector's boxes already drawn.

## What to do on each frame

- **Delete** a box that is not a person, or that is a second box for the same person
  (for example a lower-body box on top of a full-body box of the same person).
- **Keep** a box for every visible person, including a person behind or beside another.
- **Draw** a box for any visible person the detector missed.
- Tick **Unsure** if the crowd on the left or an edge sliver is too hard to call.
- Submit the task, then go to the next frame.

Time: about 2–3 minutes per frame, so about 1–1.5 hours in total. Do the crowded frames
last so you can take breaks.

When you are done, export the project as JSON (**Export** button) and save it as
`labelling/export.json`, then tell me. I will score the de-duplication rule against it.
