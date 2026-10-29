"""Complete the Coriolis matrix consumed by the upstream swing controller."""
import pinocchio as pin

def complete_bias(robot):
    # computeAllTerms fills nle but does not populate data.C in this runtime.
    pin.computeCoriolisMatrix(robot.model,robot.data,robot.current_config.get_q(),robot.current_config.get_dq())
