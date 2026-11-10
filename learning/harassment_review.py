"""Build a read-only review packet from Happy B/C evidence, never actor labels."""
import argparse
import json
from pathlib import Path

from learning.dataset import canonical, digest, parse, require
from learning.evidence import safe_path


CRITERIA = [
    dict(id='observe', condition='敌方未开练', desired='保持安全距离观察敌方动向',
         evidence=['己方当前可见的敌军位置及动向', '己方位置与威胁距离', '敌方未开练的可见证据']),
    dict(id='steal', condition='敌方已开练且存在可抢怪机会', rank=1, desired='优先抢怪',
         evidence=['敌方正在攻击野怪的可见证据', '野怪血量与己方可用攻击/技能', '距离、法力、冷却及安全条件']),
    dict(id='finish', condition='无可行抢怪机会且存在可击杀残血敌军', rank=2, desired='击杀残血敌方单位',
         evidence=['更高优先级机会不可行的证据', '目标可见血量、身份与可达性', '己方可用伤害及安全条件']),
    dict(id='pressure', condition='无可行抢怪或残血击杀机会', rank=3, desired='压大法师血线',
         evidence=['敌方已开练的可见证据', '更高优先级机会不可行的证据', '大法师可见状态与安全接近条件']),
]


def build(review_blob, pressure_blob, root):
    review, pressure = parse(review_blob), parse(pressure_blob)
    require(review.get('schema') == 'dayuan-human-harassment-user-review-v1', 'unsupported_review')
    require(pressure.get('schema') == 'dayuan-happy-pressure-evidence-v1', 'unsupported_pressure')
    expected = ['抢怪', '击杀残血敌方单位', '压大法师血线']
    require(review['policy']['enemy_creeping'] == expected, 'policy_changed_review_criteria')
    require(review['policy']['enemy_not_creeping'] == '保持安全距离观察敌方动向',
            'policy_changed_review_criteria')
    source = dict(review_sha256=digest(review_blob), pressure_sha256=digest(pressure_blob))
    games = {}
    for key in ('B', 'C'):
        human, game = review['replays'][key], pressure['games'][key]
        replay, orders = game['replay'], game['pressure']
        require(all(human[k] == replay[k] for k in ('sha256', 'player_id', 'file')),
                'replay_identity_mismatch')
        require(orders['player_id'] == replay['player_id'], 'player_mismatch')
        require(orders['schema'] == 'dayuan-human-pressure-orders-v1', 'unsupported_orders')
        # A future richer source needs a separate adapter, not automatic approval here.
        require(orders['player_view_reconstructed'] is False and
                orders['engine_effects_verified'] is False and orders['training_labels'] == 0,
                'unsupported_evidence_level')
        window = human['requested_review_window_ms']
        require(type(window) is list and len(window) == 2 and
                all(type(t) is int and t >= 0 for t in window) and window[0] <= window[1],
                'invalid_window')
        require(orders['target_window_ms'][0] <= window[0] <= window[1] <= orders['target_window_ms'][1],
                'window_outside_extraction')
        path = safe_path(Path(root).resolve(), replay['local_path'])
        actual_hash = digest(path.read_bytes()) if path.is_file() else None
        raw = dict(path=replay['local_path'], expected_sha256=replay['sha256'],
                   actual_sha256=actual_hash, status='missing' if actual_hash is None else
                   'matched' if actual_hash == replay['sha256'] else 'hash_mismatch')
        candidates = []
        # Preserve original indices and repeated orders; ordering is a review aid only.
        for index, order in enumerate(orders['typed_target_orders']):
            if window[0] <= order['timeslot_ms'] <= window[1]:
                candidates.append(dict(
                    id=digest(canonical([source, key, index])),
                    source_pointer=f'/games/{key}/pressure/typed_target_orders/{index}',
                    order=order, criterion=None, player_visible_state=None,
                    actual_effect=None, eligibility='needs_state_alignment'))
        candidates.sort(key=lambda item: item['order']['timeslot_ms'])
        games[key] = dict(replay=replay, raw_replay=raw, review_anchor_ms=window,
            user_report=human['user_assessment'], reported_sequence=human['reported_sequence'],
            event_alignment='not_established',
            criteria=[dict(**c, assessment='unknown', missing_evidence=c['evidence']) for c in CRITERIA],
            typed_order_candidates=candidates,
            coverage=dict(anchor_typed_candidates=len(candidates),
                extraction_window_ms=orders['target_window_ms'],
                extraction_unknown_target_orders=orders['unknown_target_orders'],
                extraction_other_typed_target_orders=orders['other_typed_target_orders'],
                gaps=orders['gaps'], omitted=orders['omitted'], undecoded_blocks=orders['undecoded_blocks']),
            limitations=['目标类型线索不等于发令时可见状态、实际攻击或战果',
                         '未知目标订单只有整个提取窗口的统计，不能推算审核窗口内数量',
                         '人工叙述未逐事件定时，候选订单不与叙述强行关联',
                         '开练、安全距离、残血与抢怪机会尚无数值标注'])
    return dict(schema='dayuan-harassment-review-packet-v1', sources=source,
                scope=review['policy']['scope'], dataset_use='diagnostic_only',
                positive_demonstrations_approved=False, training_labels=0, games=games)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--review', type=Path, required=True)
    parser.add_argument('--pressure', type=Path, required=True)
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    report = build(args.review.read_bytes(), args.pressure.read_bytes(), args.root)
    with args.out.open('x', encoding='utf8') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({key: dict(raw_replay=g['raw_replay']['status'],
          candidates=len(g['typed_order_candidates'])) for key, g in report['games'].items()}))


if __name__ == '__main__':
    main()
