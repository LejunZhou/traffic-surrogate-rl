# Three-lane DeepONet field examples

Recreate the four panels of the ACC manuscript's DeepONet figure using the frozen busier-ramp M15 study. Use PPO seed 0, its development-selected checkpoint and the five-member plant used to train that checkpoint. Select one typical ID episode by distance to median SUMO total time spent and one congestion example per split by the most intervals above the breakdown threshold among sustained-breakdown episodes. Break ties by profile and traffic seed. Select cases from archived SUMO outcomes before computing DeepONet errors.

Replay the exact frozen traffic profile and policy in SUMO. Verify that episode metrics reproduce archived evaluation records. Feed the resulting mainline demand and admitted ramp inflow into DeepONet. Compare the predicted per-lane density and aggregate exit flow against the same microscopic run on the 19-station, 120-interval grid. Use common physical scales and export a PNG and a paper-ready PDF.
