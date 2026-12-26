"""Upper-body posture, gaze, arm swing and defensive reach targets."""

import numpy as np

from .anatomy import UP, norm, smooth, unit
from .gait import blur, rate, runs
from .timeline import HZ, J


RECEIVE_TICKS = round(.48*HZ)


def receptions(hands):
    """Exclude dribble returns and brief one-handed swats."""
    receive = np.zeros(len(hands), bool)
    for a, b in runs(~hands.any(1)):
        if b < len(hands) and b-a >= RECEIVE_TICKS and hands[b].all():
            receive[b] = True
    return receive


def _carry(hands, ball, pelvis, h):
    """Include short gaps between pushes when carrying a dribble."""
    control = hands.astype(float)
    close = smooth((.61*h - norm((ball-pelvis)[:, :2]))/(.20*h))
    for i in range(2):
        for start, stop in runs(~hands[:, i]):
            if start and stop < len(hands):
                dribble = smooth((.72 - (stop-start)/HZ)/.27)
                control[start:stop, i] = dribble * close[start:stop].min()
    return blur(control, 64)


def _marking(root, f, left, gait, opponents, side):
    """Read which shoulder needs to protect space, without reaching for contact."""
    if opponents is None or not gait.free.any():
        return np.zeros((len(root), 2))
    gap = opponents-root[:, None, :2]
    distance = norm(gap)
    lateral = (gap*left[:, None, :2]).sum(2)
    # Blend threats on each side. A nearest-player switch must not
    # snap an elbow across the chest. Break ties with the lead hand.
    # Fade over 45 degrees behind the shoulder line. A tight trail
    # should leave the front arm as free as a distant one.
    ahead = (gap*f[:, None, :2]).sum(2)
    visible = smooth(1.+ahead/np.maximum(distance/np.sqrt(2.), 1.e-6))
    near = smooth((3.05-distance)/1.72)*visible
    toward = smooth(.5+(lateral-.23*side)/1.08)
    pressure = np.column_stack(((near*toward).max(1), (near*(1.-toward)).max(1)))
    seen = pressure[np.maximum(0, np.arange(len(root))-gait.delay)]
    return blur(seen, 90)


def _torso(rig, p, f, left, gait, hands, focus, defender, ready, sway, guarding, shots=(), ball=None):
    h = rig.height
    pelvis = p[:, J["pelvis"]]
    ball = focus if ball is None else ball
    speed = norm(gait.velocity)
    # Cap the transient acceleration before filtering. A reversal in the
    # path can otherwise flip the capped lean between ticks at a gather.
    accel = blur(np.clip(rate(gait.velocity), -6., 6.), 36)
    # Let the shoulders lead a cut and counter the advancing thigh. The
    # hands quiet that rhythm on a gather without locking the upper trunk.
    control = _carry(hands, ball, pelvis, h)
    handling = control.max(1)
    # A central catch changes the supporting hand without moving the
    # shoulder girdle. Follow the side of the ball during a live dribble.
    offset = abs(((ball-pelvis)*left).sum(1))/h
    dribble = np.maximum(gait.drive, smooth(offset/.14))
    carry = (control[:, 1] - control[:, 0])*dribble
    ahead_of_hip = ((ball-pelvis)*f).sum(1)/h
    front = smooth((ahead_of_hip+.16)/.29)
    low = blur(handling * dribble * front * smooth((.78*h-ball[:, 2])/(.26*h)), 40)
    stride = np.sin(2*np.pi*gait.cycle)*gait.drive
    turn = blur(np.clip((rate(f)*left).sum(1), -4., 4.), 45)
    yaw = -(.112 + .065*smooth((speed-1.5)/3.))*stride*(1.-.63*handling)
    yaw += .045*turn + .13*blur(carry*(2*front-1), 32)
    # A player's trunk folds over a braking plant before the floor
    # reaction straightens the hips and lifts the shooting shoulder.
    load = gait.compression
    plant = blur(smooth((-(accel*f).sum(1)-.8)/4.5)*gait.drive, 42)
    weight = blur(gait.feet[:, 0].astype(float)-gait.feet[:, 1], 42)
    lean = .05 + .055*ready + defender*(.28-.19*ready)
    lean += .022*np.minimum(speed, 6.) + .24*load + .16*low
    # Counter inertial braking without double-counting the forward
    # acceleration term below. Ease out deep flexion over a hard plant.
    lean += (.17 + .02*handling)*plant + .315*gait.reversal
    side = .031*sway + .033*weight - .085*carry*low
    if gait.free.any():
        # See play over the shoulder while the hips open toward travel.
        # Let the player load one side in a hold and fold forward into
        # a cut. A defender already has a more pronounced base hinge.
        seen = focus[np.maximum(0, np.arange(len(p))-gait.delay)]
        ray = seen-pelvis
        lateral = (ray*left).sum(1)
        look = lateral/np.maximum(1., norm(ray[:, :2]))
        facing = smooth(((unit(ray)*f).sum(1)+.95)/.8)
        glance = blur(look*facing, 60)
        rest = (1.-gait.drive)*(1.-defender)
        yaw += gait.free*(.34*glance + .14*rest*sway)
        lean += gait.free*((.089+.102*gait.settle)*(1.-.8*defender)
                           + .06*rest*sway + .055*weight**2)
        side += gait.free*(.066*rest*sway+.039*weight)
        # The loaded hip leads the shoulder as a wing settles on the
        # outside leg to see both the passer and the basket.
        side += .056*gait.split
        yaw += .18*gait.split
        # Turn the guarding shoulder into a nearby cutter. Let the
        # shoulder lead as the forearm comes up between the two players.
        protect = gait.free*(guarding[:, 1]-guarding[:, 0])
        yaw += .16*protect
        side += .046*protect
        lean += .057*abs(gait.split)
        # Keep a running player's line of sight nearer the next step.
        # Players who are set can follow more of the arc with their head.
        focus = focus+gait.free[:, None]*(seen-focus)
    excess = np.maximum(0., lean-.51)
    lean += .19*np.tanh(excess/.19)-excess
    # Return to a slight oblique stance as the ball clears the set point.
    # The shooting shoulder comes forward and up, then unwinds on landing.
    ticks = np.arange(len(p))
    # Meet a lateral rebound with the chest. The far arm otherwise
    # reaches across the ribs while the hips still face down court.
    for catch in np.flatnonzero(receptions(hands)):
        ray = ball[catch]-pelvis[catch]
        angle = np.arctan2(ray @ left[catch], ray @ f[catch])
        twist = np.sign(angle)*np.clip(abs(angle)-.45, 0., .72)
        twist *= smooth((abs(ray @ left[catch])/h-.08)/.12)
        # Retain the turn during a prolonged hold on that side. A
        # short catch-and-go unwinds as the ball rolls into the lane.
        end = catch
        while end < len(p) and hands[end].all():
            lateral = (ball[end]-pelvis[end]) @ left[end]
            if np.sign(twist)*lateral < .12*h:
                break
            end += 1
        unwind = max(catch+24, end)
        opening = smooth((ticks-catch+RECEIVE_TICKS)/(RECEIVE_TICKS-9))*smooth((unwind-ticks)/25)
        yaw = np.clip(yaw + opening*twist, -.94, .94)
    aim = np.zeros(len(p))
    for release, kind, hand in shots:
        dt = ticks-release
        running = kind in ("layup", "floater", "finger_roll", "reverse_layup", "dunk", "alley_oop")
        lift = smooth((dt+39)/26)*smooth((47-dt)/40)
        shoot = 2*hand-1
        # Open the shoulder through extension, then let the trunk drift
        # back as the shooting arm follows the ball. A running takeoff
        # retains forward inclination longer as the free knee rises.
        follow = smooth((dt+1)/21)
        yaw += lift*((.11+.068*follow)*shoot-yaw)
        run_in = .065*smooth((-dt-8)/16) if running else 0.
        lean += lift*(.052 + run_in - .114*follow-lean)
        side += lift*(.06*shoot-side)
        aim = np.maximum(aim, lift)
    ahead = np.cos(yaw[:, None])*f + np.sin(yaw[:, None])*left
    tilt = lean[:, None]*ahead + .024*accel*(1.-aim[:, None])
    tilt += side[:, None]*left
    up = unit(UP + tilt)
    across = unit(np.cross(up, ahead))
    spine = pelvis + .105*h*unit(UP + .8*tilt)
    chest = spine + .165*h*up
    shoulders = chest + .016*h*up
    neck = chest + .071*h*unit(UP + .6*tilt)
    head = neck + .064*h*unit(UP + .2*tilt)
    view = focus-head
    lateral, along = (view*left).sum(1), (view*f).sum(1)
    # Behind the shoulders a target ceases to guide gaze. Fade the turn
    # to neutral instead of flipping between opposite yaw limits at ±pi.
    angle = np.arctan2(lateral, along)
    yaw = np.clip(angle, -1.1, 1.1)*smooth((np.pi-abs(angle))/.9)
    pitch = np.clip(np.arctan2(view[:, 2], np.hypot(lateral, along)), -.62, .54)
    # Follow a high ball partly with the eyes. Vary the head response
    # with stance and travel instead of locking the whole team at the limit.
    run = smooth((speed-.8)/2.9)
    pitch *= 1.-gait.free*(.22+.35*run+.13*(1.-defender))
    yaw *= 1.-gait.free*.32*run
    # Filter angles, not distances. One distant rim sample must not pull
    # attention faster than a nearby ball. The window bounds a complete
    # 2.2 radian neck turn to <450 degrees per second at 120 Hz.
    angles = np.column_stack((yaw, pitch))
    width = 35
    pad = np.pad(angles, ((width//2, width//2), (0, 0)), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(pad, width, axis=0)
    turn, pitch = np.hsplit(blur(windows.mean(axis=-1), 12), 2)
    gaze = np.cos(turn)*f + np.sin(turn)*left
    ear = np.cross(UP, gaze)
    nose = np.cos(pitch)*gaze + np.sin(pitch)*UP
    crown = np.cross(nose, ear)
    # Transfer part of the nod into the neck, so the head itself tracks
    # the arc in profile. Preserve neck-to-head length.
    head = neck + .064*h*unit(UP + .2*tilt + .33*(crown-UP))
    for name, point in (("spine", spine), ("chest", chest), ("neck", neck),
                        ("head", head), ("head_top", head + .062*h*crown),
                        ("nose", head + .061*h*nose)):
        p[:, J[name]] = point
    for prefix, sign in (("l_", 1), ("r_", -1)):
        p[:, J[prefix+"shoulder"]] = shoulders + .108*h*sign*across
        p[:, J[prefix+"ear"]] = head + .043*h*sign*ear
        p[:, J[prefix+"eye"]] = head + h*(.048*nose + .013*crown + sign*.017*ear)


def _arm_intent(rig, p, f, left, gait, ball, hands, jump, defender, side, guarding):
    """Yield each free palm target before the approach and contact solve."""
    contest = np.zeros(len(p))
    control = _carry(hands, ball, p[:, J["pelvis"]], rig.height)
    # Fold the free forearm across the driving lane for balance. Release
    # it as the second hand joins the gather or the player loses the ball.
    shield = smooth((rig.height*.83-ball[:, 2])/(.24*rig.height))*gait.drive
    shield = blur(shield, 45)
    if defender.any():
        # Smooth the perceived ball position and delay the response. Track
        # a fast bounce with the arm instead of mirroring each collision.
        seen = blur(ball, 54)[np.maximum(0, np.arange(len(p))-8)]
        relative = seen-p[:, J["chest"]]
        distance = norm(relative[:, :2])
        nearby = smooth((4.5-distance)/3.4)
        front = smooth(((relative*f).sum(1)+.15)/.6)
        threat = nearby*front
        lift = smooth((relative[:, 2]+.4)/.95)
        # A grounded close-out can still get one hand above the
        # shoulder. Use the ball's rise and a shorter reaction delay
        # than the tracking motion of the whole arm.
        high_ball = smooth((ball[:, 2]-.88*rig.height)/(.19*rig.height))
        closeout = blur(high_ball, 90)[np.maximum(0, np.arange(len(p))-7)]
        for a, b in runs(jump > 0):
            # Anticipate the contest from the last plant, then bring both
            # arms back into the defensive stance during the landing.
            ticks = np.arange(len(p))
            contest = np.maximum(contest, smooth((ticks-a+23)/32)*smooth((b+25-ticks)/33))
        # Commit to a side at the plant. A ball passing over the midline
        # should not switch the reaching arm halfway through a jump.
        lead_left = np.zeros(len(p), bool)
        # A turning defender should not start a second closeout when
        # an already released shot crosses the midline far overhead.
        reachable = smooth((1.12-relative[:, 2]/rig.height)/.5)
        attack = closeout * threat * reachable
        for a, b in runs(np.maximum(contest, attack) > .01):
            # Near the midline, prefer the dominant hand.
            lead_left[a:b] = relative[a] @ left[a] >= .045*rig.height*side
    h = rig.height
    carriage = _free_carriage(p, f, left, gait, ball, defender, guarding) if gait.free.any() else None
    for i, prefix in enumerate(("l_", "r_")):
        sign = 1-2*i
        outward = sign*left
        shoulder = p[:, J[prefix+"shoulder"]]
        swing = sign*np.sin(2*np.pi*gait.cycle)*gait.drive
        stride = gait.drive[:, None]
        free = (.09+.054*stride+.13*swing[:, None])*f + .043*outward
        free -= (.305-.105*stride-.056*swing[:, None])*UP
        weight = control[:, 1-i]*(1-control[:, i])*shield
        protect = (.175+.044*swing[:, None])*f + .072*outward - .09*UP
        free += weight[:, None]*(protect-free)
        mix = gait.free
        if defender.any():
            # The ball-side hand follows the gathering dribble. Keep the
            # far hand wider to deny the passing lane. Recover both arms
            # toward a relaxed running position when the ball moves away.
            near_hand = smooth(.5 + (relative*outward).sum(1)/1.4)
            # Integrate the reach cue over the last tenth of a second.
            # A fast pass can cross the forward reach boundary in three
            # ticks, but the defender still has to lower the whole arm.
            cue = threat*near_hand
            window = HZ//10
            pressure = np.convolve(np.pad(cue, (window-1, 0), mode="edge"),
                                   np.full(window, 1./window), mode="valid")
            lateral = .115 + .088*nearby - .094*pressure
            stretch = .119 + .085*pressure + .048*swing
            height = -.207 + .077*nearby + .205*pressure*lift + .038*swing
            guard = stretch[:, None]*f + lateral[:, None]*outward + height[:, None]*UP
            # Reach up into the passing lane. A ball already behind the
            # defender should not rotate either arm through its socket.
            aim = unit(seen-shoulder)
            front = np.maximum(0., (aim*f).sum(axis=1, keepdims=True))
            high = unit(.88*UP + (.19+.38*front)*f + .105*outward + .29*aim)
            lead = lead_left if i == 0 else ~lead_left
            rise = attack*np.where(lead, 1., .08)
            guard += rise[:, None]*(.319*high-guard)
            # Lead with the arm nearest the ball. Keep the other arm
            # available for balance and to cover a pass or late gather.
            challenge = contest*np.where(lead, 1., .17)
            guard += challenge[:, None]*(.36*high-guard)
            free += defender[:, None]*(guard-free)
            # Lower a raised arm on an arc. A linear blend towards the
            # thigh can pass through the shoulder when the player turns
            # away and leaves the defensive stance in the same instant.
            raised = defender*(challenge+(1.-challenge)*rise)
            if raised.any():
                # The lowering arm trails the change in stance. Complete
                # the return even when the team role changes mid-flight.
                fall = round(.25*HZ)
                prior = np.lib.stride_tricks.sliding_window_view(np.pad(raised, (fall, 0)), fall+1)
                recovery = (prior*smooth(np.arange(fall+1)/fall)).max(1)
                hold = (recovery-raised)/np.maximum(1.-raised, 1.e-6)
                free += hold[:, None]*(.34*high-free)
                arc = 4.*recovery*(1.-recovery)
                free += arc[:, None]*(.155*f+.042*outward)
                # A grounded closeout takes priority over the running arms.
                mix = gait.free*(1.-recovery)
        tuck = wrist_angle = np.zeros(len(p))
        if carriage is not None:
            target, tuck, wrist_angle = next(carriage)
            free += mix[:, None]*(target-free)
            tuck = mix*tuck
            wrist_angle = mix*wrist_angle
        yield prefix, outward, swing, shoulder + h*free, tuck, wrist_angle


def _free_carriage(p, f, left, gait, ball, defender, guarding):
    """Shoulder-relative palm offsets, elbow tuck and wrist bend for open play."""
    t = np.arange(len(p))
    observed = ball[np.maximum(0, t-gait.delay)]
    ray = observed-p[:, J["chest"]]
    passing = smooth((5.-norm(ray[:, :2]))/3.)*smooth(((ray*f).sum(1)-.7)/1.4)
    passing = blur(passing, 68)*gait.settle
    side_ball = blur(np.clip((ray*left).sum(1)/1.4, -1., 1.), 60)
    # An opening develops as the shot descends. Keep a hand free
    # toward the ball rather than lifting both arms at release.
    drop = observed[np.maximum(t-32, 0), 2]-observed[:, 2]
    falling = blur(smooth(drop/.93)*(1.-gait.settle), 84)
    shoulders = unit(p[:, J["l_shoulder"]]-p[:, J["r_shoulder"]])
    chest = np.cross(shoulders, UP)
    along = blur((gait.velocity*f).sum(1), 45)
    across = blur((gait.velocity*left).sum(1), 45)
    run = smooth((abs(along)-.65)/2.)
    cut = blur(smooth((norm(gait.velocity)-.55)/1.65)*(1.-run), 72)
    brace = guarding[np.maximum(0, t-7)]
    # Only an unmarked player is free to offer an outlet. Under
    # pressure the inside arm stays loaded until the opponent clears.
    # Reserve the wide outlet gesture for wings outside the scrum.
    outside = smooth((norm(ray[:, :2])-2.65)/1.75)
    open_lane = (1.-smooth(brace.max(1)/.29))*blur(outside, 52)
    for i, sign in enumerate((1., -1.)):
        outward = sign*left
        stride = sign*np.sin(2*np.pi*gait.cycle)*gait.drive*np.tanh(along)
        # A nearby opponent draws the inside forearm across the ribs.
        # The far hand opens into the lane as the ball becomes available.
        cover = smooth(brace[:, i]/.72)
        lead = .5+.5*sign*np.tanh(across)
        drive = cut*(.22+.78*lead)
        near = .5+.5*sign*side_ball
        show = (.16+.84*near)*passing*(1.-.65*cover)
        lane = brace[:, 1-i]*(1.-gait.settle)
        spread = (1.-cover)*np.maximum(lane, falling*near*open_lane)
        # Let the shoe plant first and carry a bent elbow through the
        # ensuing weight transfer, even as forward speed crosses zero.
        reach = .047+.043*stride+.085*drive+.106*show
        width = .025+.061*defender+.085*drive
        height = -.348+.047*defender+.135*drive+.113*show
        target = reach[:, None]*chest + width[:, None]*outward + height[:, None]*UP
        target += spread[:, None]*(.125*chest+.248*outward-.084*UP-target)
        shield = .176*chest+.058*outward-.126*UP
        target += cover[:, None]*(shield-target)
        pump = (.112+.144*stride[:, None])*f + .03*outward - (.196-.088*stride[:, None])*UP
        target += run[:, None]*(pump-target)
        # Keep the elbow under a hanging hand, opening the bend plane
        # on a reach. A presented wrist unfolds as the palm moves out.
        tuck = .30-.14*spread-.14*drive
        wrist = (1.-run)*(13.*cover-10.*show+7.*drive-6.*spread)
        yield target, tuck, wrist
