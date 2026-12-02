"""Runtime bridge from actor-only robot observations to bounded history inputs."""
from sep.history_buffer import ActorHistoryBuffer


class RobotActorHistory:
    def __init__(self):
        self.buffer = ActorHistoryBuffer()

    def observe(self, step, obs):
        import numpy as np
        from experiments.robot.libero.libero_utils import quat2axisangle
        proprio = np.concatenate([obs['robot0_eef_pos'], quat2axisangle(obs['robot0_eef_quat']),
                                  obs['robot0_gripper_qpos']]).tolist()
        self.buffer.record(step, np.asarray(obs['agentview_image']).copy(),
                           np.asarray(obs['robot0_eye_in_hand_image']).copy(), proprio)

    def action(self, step, action):
        self.buffer.record_action(step, action)

    def inputs(self, step):
        import numpy as np
        from PIL import Image
        from experiments.robot.openvla_utils import resize_image_for_policy
        history = self.buffer.snapshot(step)
        raw = history.pop('_raw_images')
        history['proprio'] = list(history['proprio'])
        history['recent_controller_actions'] = [list(a) for a in history['recent_controller_actions']]
        history['image_path'] = '<actor-history-primary>'
        history['wrist_image_path'] = '<actor-history-wrist>'
        history['_images'] = tuple(Image.fromarray(np.asarray(resize_image_for_policy(
            np.asarray(frame)[::-1, ::-1], 224))).convert('RGB') for frame in raw)
        return history

    def image_memory_bytes(self):
        return sum(row['primary'].nbytes + row['wrist'].nbytes
                   for row in self.buffer._observations)
