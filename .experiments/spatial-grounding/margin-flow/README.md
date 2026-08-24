# Roadside experiment

From .experiments/spatial-grounding with the project bench Python:
discover.py --margin, marking_runs.py check_paint, marking_runs.py margin_review, marking_runs.py margin_video,
flow_runs.py flow_video --margin, flow_runs.py verify_flow --margin. Videos refuse to overwrite.
Uses the same clip-specific cached paint strip as paint-flow. marking_runs.py inspect_edges
generated cross.png for review of the unmarked road sections.

Bright ridges near one lane width beyond the dashed line vote per 40-unit
section for a quadratic boundary. Withhold labels within 3 reference pixels
of the edge. Beyond-edge extends one lane width outside and can include
parked vehicles without a link. Neither a legal shoulder nor a violation is
inferred. Of 1,968 former outer observations, 260 are ambiguous and 250
beyond. 30/35 retained manual lane checks, 5 unanswered.

The three other main road sections use the half-width of the inferred
traffic envelope, with a 5-pixel dead band. Hollow markers are side only.
Two frames: 6/13 side checks answered correctly (all NW-W), 2 withheld,
5 unmatched. Two parked cars checked twice were used to refine the search
extent, not independent validation. No side-street lane claims.
