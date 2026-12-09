# Failure examples: t2t_onehot (split 90/10, depth 1)

## add_carry_units

| query | pred | true |
| --- | --- | --- |
| `7+9` | `   ` | `16 ` |
| `6+4` | `+  ` | `10 ` |

## ans_len_1

| query | pred | true |
| --- | --- | --- |
| `1+5` | `   ` | `6  ` |
| `2-2` | `   ` | `0  ` |

## ans_len_2

| query | pred | true |
| --- | --- | --- |
| `4-7` | `   ` | `-3 ` |
| `0-7` | `   ` | `-7 ` |

## combo_1+1

| query | pred | true |
| --- | --- | --- |
| `4-7` | `   ` | `-3 ` |
| `0-7` | `   ` | `-7 ` |

## op_minus

| query | pred | true |
| --- | --- | --- |
| `4-7` | `   ` | `-3 ` |
| `0-7` | `   ` | `-7 ` |

## op_plus

| query | pred | true |
| --- | --- | --- |
| `1+5` | `   ` | `6  ` |
| `7+9` | `   ` | `16 ` |

## result_1d

| query | pred | true |
| --- | --- | --- |
| `1+5` | `   ` | `6  ` |
| `2-2` | `   ` | `0  ` |

## result_2d

| query | pred | true |
| --- | --- | --- |
| `7+9` | `   ` | `16 ` |
| `6+4` | `+  ` | `10 ` |

## result_neg

| query | pred | true |
| --- | --- | --- |
| `4-7` | `   ` | `-3 ` |
| `0-7` | `   ` | `-7 ` |

## sub_borrow_units

| query | pred | true |
| --- | --- | --- |
| `4-7` | `   ` | `-3 ` |
| `0-7` | `   ` | `-7 ` |

## sub_cross_zero

| query | pred | true |
| --- | --- | --- |
| `4-7` | `   ` | `-3 ` |
| `0-7` | `   ` | `-7 ` |
