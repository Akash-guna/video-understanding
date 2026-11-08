# MVP TODO

The first MVP is ready after the following four milestones are complete.

## 1. Make the agent SVT-agnostic

- [x] Make `--svt` optional.
- [x] Allow the agent to accept a video without an SVT.
- [x] Add general video/frame inspection tools so the agent can sample and inspect frames directly.
- [x] Expose SVT retrieval as an optional tool when an SVT is available.
- [x] Preserve the current SVT-assisted workflow and tests.

**Complete when:** the same agent can answer using video only, or use SVT retrieval when both video and SVT are supplied.

## 2. Finalize the agent-facing SVT schema

- [ ] Decide whether detections are addressed by class, tracked instance, or both.
- [ ] Define class-level semantics such as `selector: "any"` for multiple detections of the same class.
- [ ] Define which operations require tracking and which work on frame-level detections.
- [ ] Decide how to store detector confidence, alternative labels, boxes, keypoints, frame metadata, and the associated video path.
- [ ] Version and validate the schema while retaining compatibility with existing demo SVTs where practical.

**Complete when:** the schema, query semantics, validator, and example files are documented and accepted by the agent.

## 3. Generate SVTs for a video subset

- [ ] Select the initial benchmark subset and videos.
- [ ] Run object detection and human pose estimation.
- [ ] Add tracking only where the finalized schema or supported operators require it.
- [ ] Convert the outputs into the finalized SVT format.
- [ ] Validate frame/video alignment, boxes, keypoints, classes, and optional identities.
- [ ] Render overlays and manually inspect a sample before processing the full subset.

**Complete when:** a representative group of real videos has validated SVTs that can be queried end to end by the agent.

## 4. Handle mismatched or uncertain object names

- [ ] Detect when a question entity does not confidently match the SVT vocabulary.
- [ ] Generate multiple plausible SVT class or instance candidates.
- [ ] Retrieve representative crops for those candidates.
- [ ] Rerank candidates using text-image similarity and, when needed, visual-model verification.
- [ ] Support ambiguous mappings without prematurely forcing one label.
- [ ] Add a fallback for objects that were not detected at all.
- [ ] Measure entity-resolution accuracy, retrieval recall, runtime, and visual-model cost.

**Complete when:** the agent can recover from cases such as a question saying `pillow` while the detector/SVT says `blanket`, and still retrieve the correct evidence.

## First MVP readiness

- [x] Video-only agent path works.
- [x] Optional SVT-assisted path works.
- [ ] The SVT schema is documented and validated.
- [ ] Real videos have generated, visually checked SVTs.
- [ ] Entity-name mismatches have an evaluated resolution path.
- [ ] At least one end-to-end benchmark subset has reproducible results and saved traces.
