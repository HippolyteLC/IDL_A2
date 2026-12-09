# Failure examples: t2t_binary (split 90/10, depth 1)

## add_carry_units

| query | pred | true |
| --- | --- | --- |
| `7+9` | `-3 ` | `16 ` |
| `6+4` | `-3 ` | `10 ` |

## ans_len_1

| query | pred | true |
| --- | --- | --- |
| `1+5` | `-3 ` | `6  ` |
| `2-2` | `-3 ` | `0  ` |

## ans_len_2

| query | pred | true |
| --- | --- | --- |
| `0-7` | `-3 ` | `-7 ` |
| `7+9` | `-3 ` | `16 ` |

## combo_1+1

| query | pred | true |
| --- | --- | --- |
| `0-7` | `-3 ` | `-7 ` |
| `1+5` | `-3 ` | `6  ` |

## op_minus

| query | pred | true |
| --- | --- | --- |
| `0-7` | `-3 ` | `-7 ` |
| `5-7` | `-3 ` | `-2 ` |

## op_plus

| query | pred | true |
| --- | --- | --- |
| `1+5` | `-3 ` | `6  ` |
| `7+9` | `-3 ` | `16 ` |

## result_1d

| query | pred | true |
| --- | --- | --- |
| `1+5` | `-3 ` | `6  ` |
| `2-2` | `-3 ` | `0  ` |

## result_2d

| query | pred | true |
| --- | --- | --- |
| `7+9` | `-3 ` | `16 ` |
| `6+4` | `-3 ` | `10 ` |

## result_neg

| query | pred | true |
| --- | --- | --- |
| `0-7` | `-3 ` | `-7 ` |
| `5-7` | `-3 ` | `-2 ` |

## sub_borrow_units

| query | pred | true |
| --- | --- | --- |
| `0-7` | `-3 ` | `-7 ` |
| `5-7` | `-3 ` | `-2 ` |

## sub_cross_zero

| query | pred | true |
| --- | --- | --- |
| `0-7` | `-3 ` | `-7 ` |
| `5-7` | `-3 ` | `-2 ` |
