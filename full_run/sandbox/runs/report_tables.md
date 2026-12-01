| Class | Servers | Usable (1+ tools) | Rate | Wilson 95% CI |
|---|---|---|---|---|
| March GitHub servers, their own remote URL | 63 | 42 | 66.7% | 54.4% to 77.1% |
| March GitHub servers, self-hosted from a published package | 5 | 3 | 60.0% | 23.1% to 88.2% |
| Registry sample: stdio package, no required secret | 300 | 231 | 77.0% | 71.9% to 81.4% |
| Registry sample: remote, no declared auth | 300 | 175 | 58.3% | 52.7% to 63.8% |
| March Smithery servers, vendor's own URL | 2 | 2 | 100.0% | 34.2% to 100.0% |
| March Smithery servers, self-hosted | 6 | 3 | 50.0% | 18.8% to 81.2% |

- **March GitHub servers, their own remote URL** failures: auth_required 8, http_not_found 5, dns_connect 4, payment_required 2, rate_limited 1, http_server_error 1
- **March GitHub servers, self-hosted from a published package** failures: entrypoint_unknown 1, needs_local_service 1
- **Registry sample: stdio package, no required secret** failures: needs_config 14, exited_without_handshake 12, crashed 10, install_failed 8, broken_package 8, needs_secret 5, entrypoint_unknown 3, missing_extra 2, binary_incompatible 2, timeout 2, needs_host_tool 2, oom 1
- **Registry sample: remote, no declared auth** failures: auth_required 97, dns_connect 8, http_not_found 8, http_server_error 6, protocol_error 3, redirect_cross_origin 2, timeout 1
- **March Smithery servers, vendor's own URL** failures: 
- **March Smithery servers, self-hosted** failures: needs_secret 2, exited_without_handshake 1

March GitHub servers usable by either route today: 43 of 65
March Smithery servers recovered by either route: 3 of 24
| Smithery server | March auth | Vendor URL | Self-hosted (package) |
|---|---|---|---|
| LinkupPlatform/linkup-mcp-server | required | none found | needs_secret (linkup-mcp-server) |
| exa | none | usable | usable (exa-mcp-server) |
| brave | optional | none found | needs_secret (@brave/brave-search-mcp-server) |
| Nekzus/npm-sentinel-mcp | none | none found | usable (@nekzus/mcp-server) |
| linxule/lotus-wisdom-mcp | none | usable | usable (lotus-wisdom-mcp) |
| sgroy10/speclock | none | none found | exited_without_handshake (speclock) |

| Frame | Servers in registry | Usable (estimate) | 95% range |
|---|---|---|---|
| Stdio package, no required secret | 21,298 | 16,399 | 15,316 to 17,337 |
| Remote only, no declared auth (Smithery-hosted excluded) | 43,280 | 25,247 | 22,801 to 27,601 |
| Total | 64,578 | 41,646 | 38,118 to 44,938 |

Smithery-hosted remotes marked provider_shutdown (not contacted): 218 servers, 217 with no other remote, 217 with no keyless package either.

Namespaces with 50+ servers: 50, holding 17,126 of 76,115 servers.
| Sample | Mass-publisher servers usable | Other servers usable |
|---|---|---|
| b_stdio_keyless | 73 of 90 (81.1%) | 158 of 210 (75.2%, CI 69.0% to 80.6%) |
| c_remote_open | 52 of 58 (89.7%) | 123 of 242 (50.8%, CI 44.6% to 57.1%) |

One server per namespace, mass publishers excluded: stdio 10,241 namespaces (about 7,705 usable), remote-only 29,503 (about 14,995 usable), total about 22,700 (20,212 to 25,088).

{
 "a_remote": {
  "label": "March GitHub servers, their own remote URL",
  "n": 63,
  "usable": 42,
  "rate": 0.6666666666666666,
  "ci": [
   0.5436701013442413,
   0.7705055018729168
  ],
  "answered_zero_tools": 0,
  "median_tools": 14,
  "median_seconds_usable": 0.8,
  "retried_exe": 0,
  "retried_exe_ok": 0,
  "retried_mcp_v1": 0,
  "retried_mcp_v1_ok": 0,
  "oom_retried": 0,
  "oom_retried_ok": 0,
  "remote_fallbacks_ok": 2
 },
 "a_selfhost": {
  "label": "March GitHub servers, self-hosted from a published package",
  "n": 5,
  "usable": 3,
  "rate": 0.6,
  "ci": [
   0.23071993220883708,
   0.8823817688407467
  ],
  "answered_zero_tools": 0,
  "median_tools": 14,
  "median_seconds_usable": 7.2,
  "retried_exe": 0,
  "retried_exe_ok": 0,
  "retried_mcp_v1": 1,
  "retried_mcp_v1_ok": 1,
  "oom_retried": 0,
  "oom_retried_ok": 0,
  "remote_fallbacks_ok": 0,
  "by_runtime": {
   "npm": [
    1,
    3
   ],
   "pypi": [
    2,
    2
   ],
   "oci": [
    0,
    0
   ]
  }
 },
 "b_stdio_keyless": {
  "label": "Registry sample: stdio package, no required secret",
  "n": 300,
  "usable": 231,
  "rate": 0.77,
  "ci": [
   0.7191436245386645,
   0.8140289232625583
  ],
  "answered_zero_tools": 0,
  "median_tools": 7,
  "median_seconds_usable": 11.0,
  "retried_exe": 9,
  "retried_exe_ok": 6,
  "retried_mcp_v1": 16,
  "retried_mcp_v1_ok": 12,
  "oom_retried": 7,
  "oom_retried_ok": 4,
  "remote_fallbacks_ok": 0,
  "by_runtime": {
   "npm": [
    169,
    212
   ],
   "pypi": [
    58,
    80
   ],
   "oci": [
    4,
    8
   ]
  },
  "usable_namespaces": 161,
  "usable_top_namespaces": [
   [
    "io.github.mrfentmen",
    39
   ],
   [
    "io.github.pipeworx-io",
    15
   ],
   [
    "io.github.CloudCorpRecords",
    12
   ],
   [
    "io.github.gabrielmahia",
    3
   ],
   [
    "io.github.CYAN-ECLIPSE-TECHNOLOGIES-LLC",
    2
   ]
  ]
 },
 "c_remote_open": {
  "label": "Registry sample: remote, no declared auth",
  "n": 300,
  "usable": 175,
  "rate": 0.5833333333333334,
  "ci": [
   0.5268345519290606,
   0.6377248764046503
  ],
  "answered_zero_tools": 0,
  "median_tools": 7,
  "median_seconds_usable": 0.6,
  "retried_exe": 0,
  "retried_exe_ok": 0,
  "retried_mcp_v1": 0,
  "retried_mcp_v1_ok": 0,
  "oom_retried": 0,
  "oom_retried_ok": 0,
  "remote_fallbacks_ok": 0,
  "usable_namespaces": 132,
  "usable_top_namespaces": [
   [
    "io.github.sadri-dridi",
    17
   ],
   [
    "io.github.mcp-dir",
    9
   ],
   [
    "io.usefulapi",
    9
   ],
   [
    "io.github.pipeworx-io",
    8
   ],
   [
    "io.github.theluckystrike",
    4
   ]
  ]
 },
 "s_route_a": {
  "label": "March Smithery servers, vendor's own URL",
  "n": 2,
  "usable": 2,
  "rate": 1.0,
  "ci": [
   0.34237195288961925,
   1.0
  ],
  "answered_zero_tools": 0,
  "median_tools": 2,
  "median_seconds_usable": 0.9,
  "retried_exe": 0,
  "retried_exe_ok": 0,
  "retried_mcp_v1": 0,
  "retried_mcp_v1_ok": 0,
  "oom_retried": 0,
  "oom_retried_ok": 0,
  "remote_fallbacks_ok": 0
 },
 "s_route_b": {
  "label": "March Smithery servers, self-hosted",
  "n": 6,
  "usable": 3,
  "rate": 0.5,
  "ci": [
   0.18761280689940868,
   0.8123871931005913
  ],
  "answered_zero_tools": 0,
  "median_tools": 2,
  "median_seconds_usable": 9.8,
  "retried_exe": 0,
  "retried_exe_ok": 0,
  "retried_mcp_v1": 0,
  "retried_mcp_v1_ok": 0,
  "oom_retried": 0,
  "oom_retried_ok": 0,
  "remote_fallbacks_ok": 0,
  "by_runtime": {
   "npm": [
    3,
    6
   ],
   "pypi": [
    0,
    0
   ],
   "oci": [
    0,
    0
   ]
  }
 },
 "march_github_either": {
  "servers": 65,
  "with_a_target": 63,
  "usable_either_route": 43
 },
 "mass_publishers": {
  "namespaces_ge50": 50,
  "servers_in_them": 17126,
  "top": [
   [
    "io.github.mrfentmen",
    4295
   ],
   [
    "io.github.sadri-dridi",
    2366
   ],
   [
    "io.github.pipeworx-io",
    1936
   ],
   [
    "io.usefulapi",
    1506
   ],
   [
    "io.github.mcp-dir",
    1120
   ],
   [
    "io.github.CloudCorpRecords",
    607
   ],
   [
    "dev.cotlet",
    493
   ],
   [
    "io.github.theluckystrike",
    429
   ]
  ]
 },
 "one_per_namespace_projection": {
  "b_stdio_keyless": {
   "namespaces": 10241,
   "usable_est": [
    7705.133333333333,
    7064.4187246671345,
    8252.983621742545
   ],
   "big_rate": 0.8111111111111111,
   "other_rate": 0.7523809523809524,
   "other_ci": [
    0.6898172761124045,
    0.8058767329110971
   ],
   "n_big": 90,
   "n_other": 210
  },
  "c_remote_open": {
   "namespaces": 29503,
   "usable_est": [
    14995.326446280991,
    13147.748809985364,
    16835.28386145836
   ],
   "big_rate": 0.896551724137931,
   "other_rate": 0.5082644628099173,
   "other_ci": [
    0.4456410809065303,
    0.5706295583994292
   ],
   "n_big": 58,
   "n_other": 242
  }
 }
}
