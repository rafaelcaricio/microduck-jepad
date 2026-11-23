# Scientific References

`jepad` and its accompanying proprioceptive world-model training stack (in the companion `jepa-studies` repository) build directly on foundational research across **Joint-Embedding Predictive Architectures (JEPA)**, **collapse-free representation learning**, **neural conditioning**, **legged locomotion adaptation**, and **screw-theoretic kinematics**.

Every paper below is mapped to the exact concept or training/runtime component where it is used.

---

## 1. Self-Supervised World Models & Collapse Prevention

| Short Name | Citation | Where Used in `jepad` / Companion Training Stack |
|---|---|---|
| **JEPA** | Y. LeCun (2022). *A Path Towards Autonomous Machine Intelligence.* OpenReview. | Core predictive world-model design: predicting abstract latent state transitions (`Z_dyn`) rather than raw sensory observations. |
| **I-JEPA** | M. Assran, Q. Duval, I. Misra, P. Bojanowski, P. Vincent, M. Rabbat, Y. LeCun, N. Ballas (CVPR 2023). *Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture.* [arXiv:2301.08243](https://arxiv.org/abs/2301.08243) | Latent-space EMA target prediction without pixel/sensor reconstruction or negative pairs. |
| **LeJEPA / SIGReg** | R. Balestriero & Y. LeCun (2025). *LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics.* [arXiv:2511.08544](https://arxiv.org/abs/2511.08544) | Epps-Pulley characteristic-function `SIGReg` loss (`sigreg()` in the companion training stack) enforcing non-collapsed isotropic Gaussian geometry on `Z_persist` and `Z_dyn`. |
| **LeWorldModel (LeWM)** | L. Maes, Q. Le Lidec, D. Scieur, Y. LeCun, R. Balestriero (2026). *LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels.* [arXiv:2603.19312](https://arxiv.org/abs/2603.19312) | Conceptual inspiration for pairing next-latent prediction with `SIGReg` (extended in our proprioceptive trainer with a BYOL EMA target encoder and multi-horizon physical grounding). |
| **SADL** | J. Sun, Y. Feng, M. Liu, et al. (2026). *SADL: On the Demand-Supply Geometry of Representation Collapse.* [arXiv:2611.21596](https://arxiv.org/abs/2611.21596) · [zju3dv/SADL](https://github.com/zju3dv/SADL) | One-sided supply regularizer (`sadl()`) curing the BatchNorm projector blind spot between pre-projector `H` and post-projector `Z`. |
| **BYOL** | J.-B. Grill, F. Strub, F. Altché, C. Tallec, P. H. Richemond, et al. (NeurIPS 2020). *Bootstrap Your Own Latent: A New Approach to Self-Supervised Learning.* [arXiv:2006.07733](https://arxiv.org/abs/2006.07733) | Exponential Moving Average (EMA) target encoder (`tau: 0.992 -> 0.998`) stabilizing multi-step latent prediction targets. |
| **JEPA-TTT** *(online adaptation roadmap)* | Z. Zhang, S. Ye, N. Agarwal, H. N. Mahjoub, E. M. Pari, D. Khashabi, T. Shu, V. Tadiparthi (2026). *JEPA-TTT: Persistent Test-Time Training of Latent World Models for Planning under Dynamics Shifts.* [arXiv:2610.00722](https://arxiv.org/abs/2610.00722) | Foundation for planned asynchronous online test-time predictor adaptation on real hardware telemetry with a frozen encoder and bounded dense replay. |

---

## 2. Neural Architecture, Conditioning & OOD-Safe Transfer

| Short Name | Citation | Where Used in `jepad` / Companion Training Stack |
|---|---|---|
| **FiLM** | E. Perez, F. Strub, H. de Vries, V. Dumoulin, A. C. Courville (AAAI 2018). *FiLM: Visual Reasoning with a General Conditioning Layer.* [arXiv:1709.07871](https://arxiv.org/abs/1709.07871) | Origin-zeroed `Slow FiLM` (`film0`, `film1`) applying bounded feature-wise affine modulation from `Z_persist` to the frozen base locomotion trunk. |
| **LP-FT** | A. Kumar, A. Raghunathan, R. Jones, T. Ma, P. Liang (ICLR 2022). *Fine-Tuning can Distort Pretrained Features and Underperform Out-of-Distribution.* [arXiv:2202.10054](https://arxiv.org/abs/2202.10054) | Two-phase Stage-3 policy training: linear-probe / frozen-encoder adapter warmup (`it = 0..79`) followed by gentle low-LR encoder co-adaptation anchored by auxiliary `L_jepa`. |
| **TCN (Causal Conv1d)** | S. Bai, J. Z. Kolter, V. Koltun (2018). *An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling.* [arXiv:1803.01271](https://arxiv.org/abs/1803.01271) | Strictly left-padded dilated `CausalConv1d` (`dilations = 1, 2, 4`) in `leg_conv` and `dyn_conv` (zero future leakage, deterministic incremental ring inference). |
| **RMSNorm** | B. Zhang & R. Sennrich (NeurIPS 2019). *Root Mean Square Layer Normalization.* [arXiv:1910.07467](https://arxiv.org/abs/1910.07467) | Inspired `FlooredRMSNorm(0.25)` on `head_slow`, `head_leg`, and `head_dyn` (a gain-free variant with a `0.25` variance floor that deliberately preserves small-signal magnitude near zero). |

---

## 3. Legged Locomotion, Residual Control & Reinforcement Learning

| Short Name | Citation | Where Used in `jepad` / Companion Training Stack |
|---|---|---|
| **RMA** | A. Kumar, Z. Fu, D. Pathak, J. Malik (RSS 2021). *RMA: Rapid Motor Adaptation for Legged Robots.* [arXiv:2107.04034](https://arxiv.org/abs/2107.04034) | Conceptual inspiration for online proprioceptive latent-context adaptation on legged robots, extended here from privileged teacher distillation to self-supervised JEPA world modeling. |
| **Residual RL** | T. Johannink, S. Bahl, A. Nair, J. Luo, A. Kumar, M. Loskyll, J. A. Ojea, E. Solowjow, S. Levine (ICRA 2019). *Residual Reinforcement Learning for Robot Control.* [arXiv:1812.03201](https://arxiv.org/abs/1812.03201) | Zero-Harm bounded leg-only residual (`|delta| <= 0.35 rad` at export, zero at calm stand, prone self-righting, and head joints `[5:9]`) on top of a frozen symmetric base policy. |
| **Task Symmetry in RL** | M. Mittal, N. Rudin, V. Klemm, A. Allshire, M. Hutter (ICRA 2024). *Symmetry Considerations for Learning Task Symmetric Robot Policies.* [arXiv:2403.04359](https://arxiv.org/abs/2403.04359) | Exact sagittal mirror data augmentation in Stage 2 (`mirror_obs` / `mirror_act`), paired with architectural 2-batch Reynolds group averaging (`0.5*(pi(o) + M_a pi(M_o o))`) for exact upright equivariance. |
| **Asymmetric Actor-Critic** | L. Pinto, M. Andrychowicz, P. Welinder, W. Zaremba, P. Abbeel (RSS 2018). *Asymmetric Actor Critic for Image-Based Robot Learning.* [arXiv:1710.06542](https://arxiv.org/abs/1710.06542) | Privileged simulator critic (`76-D` critic obs + `10-D` terrain/actuator parameters) paired with a strictly proprioceptive `61-D` actor. |
| **PPO** | J. Schulman, F. Wolski, P. Dhariwal, A. Radford, O. Klimov (2017). *Proximal Policy Optimization Algorithms.* [arXiv:1707.06347](https://arxiv.org/abs/1707.06347) | Clipped-surrogate on-policy RL optimizer for Stage 1 (symmetric base) and Stage 3 (dual-rate adaptive policy). |
| **GAE** | J. Schulman, P. Moritz, S. Levine, M. I. Jordan, P. Abbeel (ICLR 2016). *High-Dimensional Continuous Control Using Generalized Advantage Estimation.* [arXiv:1506.02438](https://arxiv.org/abs/1506.02438) | Advantage estimation (`gamma = 0.99`, `lambda = 0.95`) in Stage 1 and Stage 3 rollouts. |

---

## 4. Robotics Kinematics & Physics Simulation

| Short Name | Citation | Where Used in `jepad` / Companion Training Stack |
|---|---|---|
| **Modern Robotics** | K. M. Lynch & F. C. Park (2017). *Modern Robotics: Mechanics, Planning, and Control.* Cambridge University Press. | Analytical forward kinematics, Screw-Jacobian stance velocity (`-(J dq + w x p)`), and linearized Cartesian foot deflection proxy (`-J(a - q)`) computed inside the ONNX graph. |
| **MuJoCo** | E. Todorov, T. Erez, Y. Tassa (IROS 2012). *MuJoCo: A physics engine for model-based control.* IEEE/RSJ IROS, pp. 5026–5033. | Physics simulation for both GPU-vectorized training (`mjlab` / MuJoCo Warp) and independent CPU verification (`PhoebeSim`). |

---

## BibTeX

```bibtex
@misc{lecun2022path,
  title={A Path Towards Autonomous Machine Intelligence},
  author={LeCun, Yann},
  year={2022},
  howpublished={OpenReview}
}

@inproceedings{assran2023ijepa,
  title={Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture},
  author={Assran, Mahmoud and Duval, Quentin and Misra, Ishan and Bojanowski, Piotr and Vincent, Pascal and Rabbat, Michael and LeCun, Yann and Ballas, Nicolas},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year={2023},
  eprint={2301.08243},
  archivePrefix={arXiv}
}

@article{balestriero2025lejepa,
  title={LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics},
  author={Balestriero, Randall and LeCun, Yann},
  journal={arXiv preprint arXiv:2511.08544},
  year={2025}
}

@article{maes2026leworldmodel,
  title={LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels},
  author={Maes, Lucas and Le Lidec, Quentin and Scieur, Damien and LeCun, Yann and Balestriero, Randall},
  journal={arXiv preprint arXiv:2603.19312},
  year={2026}
}

@article{sun2026sadl,
  title={SADL: On the Demand-Supply Geometry of Representation Collapse},
  author={Sun, Junhan and Feng, Yigui and Liu, Mingzhe and others},
  journal={arXiv preprint arXiv:2611.21596},
  year={2026}
}

@inproceedings{grill2020byol,
  title={Bootstrap Your Own Latent: A New Approach to Self-Supervised Learning},
  author={Grill, Jean-Bastien and Strub, Florian and Altch{\'e}, Florent and Tallec, Corentin and Richemond, Pierre H. and Buchatskaya, Elena and Doersch, Carl and Avila Pires, Bernardo and Guo, Zhaohan Daniel and Gheshlaghi Azar, Mohammad and Piot, Bilal and Kavukcuoglu, Koray and Munos, R{\'e}mi and Valko, Michal},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  year={2020},
  eprint={2006.07733},
  archivePrefix={arXiv}
}

@article{zhang2026jepattt,
  title={JEPA-TTT: Persistent Test-Time Training of Latent World Models for Planning under Dynamics Shifts},
  author={Zhang, Zheyuan and Ye, Suyu and Agarwal, Nakul and Mahjoub, Hossein Nourkhiz and Pari, Ehsan Moradi and Khashabi, Daniel and Shu, Tianmin and Tadiparthi, Vaishnav},
  journal={arXiv preprint arXiv:2610.00722},
  year={2026}
}

@inproceedings{perez2018film,
  title={FiLM: Visual Reasoning with a General Conditioning Layer},
  author={Perez, Ethan and Strub, Florian and de Vries, Harm and Dumoulin, Vincent and Courville, Aaron C.},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  year={2018},
  eprint={1709.07871},
  archivePrefix={arXiv}
}

@inproceedings{kumar2022lpft,
  title={Fine-Tuning can Distort Pretrained Features and Underperform Out-of-Distribution},
  author={Kumar, Ananya and Raghunathan, Aditi and Jones, Robbie and Ma, Tengyu and Liang, Percy},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2022},
  eprint={2202.10054},
  archivePrefix={arXiv}
}

@article{bai2018tcn,
  title={An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling},
  author={Bai, Shaojie and Kolter, J. Zico and Koltun, Vladlen},
  journal={arXiv preprint arXiv:1803.01271},
  year={2018}
}

@inproceedings{zhang2019rmsnorm,
  title={Root Mean Square Layer Normalization},
  author={Zhang, Biao and Sennrich, Rico},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  year={2019},
  eprint={1910.07467},
  archivePrefix={arXiv}
}

@inproceedings{kumar2021rma,
  title={RMA: Rapid Motor Adaptation for Legged Robots},
  author={Kumar, Ashish and Fu, Zipeng and Pathak, Deepak and Malik, Jitendra},
  booktitle={Robotics: Science and Systems (RSS)},
  year={2021},
  eprint={2107.04034},
  archivePrefix={arXiv}
}

@inproceedings{johannink2019residual,
  title={Residual Reinforcement Learning for Robot Control},
  author={Johannink, Tobias and Bahl, Shikhar and Nair, Ashvin and Luo, Jianlan and Kumar, Avinash and Loskyll, Matthias and Aparicio Ojea, Juan and Solowjow, Eugen and Levine, Sergey},
  booktitle={IEEE International Conference on Robotics and Automation (ICRA)},
  year={2019},
  eprint={1812.03201},
  archivePrefix={arXiv}
}

@inproceedings{mittal2024symmetry,
  title={Symmetry Considerations for Learning Task Symmetric Robot Policies},
  author={Mittal, Mayank and Rudin, Nikita and Klemm, Victor and Allshire, Arthur and Hutter, Marco},
  booktitle={IEEE International Conference on Robotics and Automation (ICRA)},
  year={2024},
  eprint={2403.04359},
  archivePrefix={arXiv}
}

@inproceedings{pinto2018asymmetric,
  title={Asymmetric Actor Critic for Image-Based Robot Learning},
  author={Pinto, Lerrel and Andrychowicz, Marcin and Welinder, Peter and Zaremba, Wojciech and Abbeel, Pieter},
  booktitle={Robotics: Science and Systems (RSS)},
  year={2018},
  eprint={1710.06542},
  archivePrefix={arXiv}
}

@article{schulman2017ppo,
  title={Proximal Policy Optimization Algorithms},
  author={Schulman, John and Wolski, Filip and Dhariwal, Prafulla and Radford, Alec and Klimov, Oleg},
  journal={arXiv preprint arXiv:1707.06347},
  year={2017}
}

@inproceedings{schulman2016gae,
  title={High-Dimensional Continuous Control Using Generalized Advantage Estimation},
  author={Schulman, John and Moritz, Philipp and Levine, Sergey and Jordan, Michael I. and Abbeel, Pieter},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2016},
  eprint={1506.02438},
  archivePrefix={arXiv}
}

@book{lynch2017modern,
  title={Modern Robotics: Mechanics, Planning, and Control},
  author={Lynch, Kevin M. and Park, Frank C.},
  year={2017},
  publisher={Cambridge University Press}
}

@inproceedings{todorov2012mujoco,
  title={MuJoCo: A physics engine for model-based control},
  author={Todorov, Emanuel and Erez, Tom and Tassa, Yuval},
  booktitle={IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)},
  pages={5026--5033},
  year={2012}
}
```
