"""Published benchmark files with SHA-256 integrity pins.

Monash TSF metadata from Monash-University/monash_tsf (9ce215ae).
"""

from __future__ import annotations

import polars as pl

SOURCES = {
    "m1_yearly": (
        "https://zenodo.org/records/4656193/files/m1_yearly_dataset.zip",
        "334ecda7a9bb5ca15764716958e0087b0db3229ec40d253ffa7603f2ae7d0cf1",
    ),
    "m1_quarterly": (
        "https://zenodo.org/records/4656154/files/m1_quarterly_dataset.zip",
        "2820f7fab538a4789541468949e52156c72b37a283f5a9d71e4e38a19b60e8c2",
    ),
    "m1_monthly": (
        "https://zenodo.org/records/4656159/files/m1_monthly_dataset.zip",
        "2780e591d1a0e3fb105575b413fcd218d59eac264af045356dbe5f85c9ff470f",
    ),
    "m3_yearly": (
        "https://zenodo.org/records/4656222/files/m3_yearly_dataset.zip",
        "08a23f5bcc4dc47acc67c8b6f08ad44c04ffcb9d714181a1744f73cdbf8d8510",
    ),
    "m3_quarterly": (
        "https://zenodo.org/records/4656262/files/m3_quarterly_dataset.zip",
        "c59f208d1ad3d38ff039e0bdc9e356fe7c83019ecd2dcae0a930b607c22b50c2",
    ),
    "m3_monthly": (
        "https://zenodo.org/records/4656298/files/m3_monthly_dataset.zip",
        "80b0c1c92b6273f12d346256d3ee29489a7b081823430ad8b3a1cc01e06ccafd",
    ),
    "m3_other": (
        "https://zenodo.org/records/4656335/files/m3_other_dataset.zip",
        "0bf0e3a260e8ebfe361e3ccb60f5d1c7fbc2b9918afff1805bccec61a221b43f",
    ),
    "m4_yearly": (
        "https://zenodo.org/records/4656379/files/m4_yearly_dataset.zip",
        "4a260dc865e9b746dda7ea3a3168db4163c858f8eb494b502128e98a4175f6aa",
    ),
    "m4_quarterly": (
        "https://zenodo.org/records/4656410/files/m4_quarterly_dataset.zip",
        "0a41bd81bd8d18ee51df83b29832d8909dc4edae9aeb2ac6f7ef21b7ef561a23",
    ),
    "m4_monthly": (
        "https://zenodo.org/records/4656480/files/m4_monthly_dataset.zip",
        "473aa4fc814b625174be2b5615959f35f85f566fbed09c30acf44c350b2a1efe",
    ),
    "m4_weekly": (
        "https://zenodo.org/records/4656522/files/m4_weekly_dataset.zip",
        "5144147e7e02830f6afb9543e798a06caa9e7dc10db00cc7502af23a51f45942",
    ),
    "m4_daily": (
        "https://zenodo.org/records/4656548/files/m4_daily_dataset.zip",
        "0f07fc3b67a93be1865de7853e06d8ad212f1a8cb8436ba859920cfe5625d889",
    ),
    "m4_hourly": (
        "https://zenodo.org/records/4656589/files/m4_hourly_dataset.zip",
        "18085bd3c34e41cdc07441aa61c5610dac9e916b9489a6a381f8e89fd01c8a66",
    ),
    "vn1-forecasting-competition": (
        "https://supchains.com/downloads/vn1-forecasting-competition.zip",
        "0b5fe01aca827fb223533afe50e234e568ab304164c22e5d93037a69289e23a9",
    ),
    "vn2-inventory-competition": (
        "https://supchains.com/downloads/vn2-inventory-competition.zip",
        "582fb9a3849ae3a9250c2108a65562ef9d45abd653cc3e79d28f8b8f9cfdba81",
    ),
    "hierarchy": (
        "https://nixtla-public.s3.amazonaws.com/hierarchical-data/datasets.zip",
        "6512d9aa80f111ee26480bc6f3f4eb3b5655d4ceecc384933100edc85adf704b",
    ),
    "long": (
        "https://nhits-experiments.s3.amazonaws.com/datasets.zip",
        "21705ed701fb9982bfbbf8155533c3fb80ab8141e221e818a8a5346d6affa1c6",
    ),
    "m5": (
        "https://raw.githubusercontent.com/Nixtla/m5-forecasts/main/datasets/m5.zip",
        "cc704ba15d6802f8262e6ec7d4c6041e4ad6366a94365e8c84f721e450eed774",
    ),
    "weather": (
        "https://zenodo.org/records/4654822/files/weather_dataset.zip",
        "adc9195b4b842673892fec1ba22cced9c42d5c4cba9a261f455ffbe96db7847b",
    ),
    "tourism_yearly": (
        "https://zenodo.org/records/4656103/files/tourism_yearly_dataset.zip",
        "20238ddb9b11465b061bbfadcc398ef01f0896a8791199381b3edc706abf0263",
    ),
    "tourism_quarterly": (
        "https://zenodo.org/records/4656093/files/tourism_quarterly_dataset.zip",
        "fa16da64f29aa04df447756cb65a5d58f8bc3d860fc22751c76850a3ffb048c3",
    ),
    "tourism_monthly": (
        "https://zenodo.org/records/4656096/files/tourism_monthly_dataset.zip",
        "6e434ad8a0ef6acb55ebee0e1d1ffe22707ea4e62c05e091326267f3a5b4a93c",
    ),
    "cif_2016": (
        "https://zenodo.org/records/4656042/files/cif_2016_dataset.zip",
        "e0a7d93d6fb66dd2bb3ceb23bec73c2f39fe9cec909b4599ca35fef22b8d8f59",
    ),
    "london_smart_meters": (
        "https://zenodo.org/records/4656072/files/london_smart_meters_dataset_with_missing_values.zip",
        "20a0ead3ad2ed7c073a9372062cbd473fdbbcf5d86d73d1c97bd3909a0cf7ac8",
    ),
    "australian_electricity_demand": (
        "https://zenodo.org/records/4659727/files/australian_electricity_demand_dataset.zip",
        "b1439c28a631766bd05ee327f1f430a887b9f53b38a8cd5c0769ded1fd4aaf5a",
    ),
    "wind_farms_minutely": (
        "https://zenodo.org/records/4654909/files/wind_farms_minutely_dataset_with_missing_values.zip",
        "4633a7255b6720347fc682003b5441e7bbd1a1097a4834cac0492852fb42e47a",
    ),
    "bitcoin": (
        "https://zenodo.org/records/5121965/files/bitcoin_dataset_with_missing_values.zip",
        "aca43bae943dbf24617e885b5165f2493578fb195a888702ec85947e727f015f",
    ),
    "pedestrian_counts": (
        "https://zenodo.org/records/4656626/files/pedestrian_counts_dataset.zip",
        "6e81cb8cad43650e7e0f754a1103fc75c960e03387bae9b91146aa3241c9aa50",
    ),
    "vehicle_trips": (
        "https://zenodo.org/records/5122535/files/vehicle_trips_dataset_with_missing_values.zip",
        "f0e4df4d85705567cfe5489267f3fdbb398155e1d29796d2b4690cbbfd054730",
    ),
    "kdd_cup_2018": (
        "https://zenodo.org/records/4656719/files/kdd_cup_2018_dataset_with_missing_values.zip",
        "3d0d2dbec3621b20c7a8ae6e6f00a63bfaebb962dca34d9f60f0ddbbde03e9bd",
    ),
    "nn5_daily": (
        "https://zenodo.org/records/4656110/files/nn5_daily_dataset_with_missing_values.zip",
        "7022d158f6e49e323f3bd76f48fb18ba78b6d013972a97980af01c56f6f4c74b",
    ),
    "nn5_weekly": (
        "https://zenodo.org/records/4656125/files/nn5_weekly_dataset.zip",
        "ce6ad3aee8cb6b665a587a40c7884e9e23d1b0f238a32dc2bdc34de7a57f3d54",
    ),
    "kaggle_web_traffic": (
        "https://zenodo.org/records/4656080/files/kaggle_web_traffic_dataset_with_missing_values.zip",
        "44e10fc187475f673e2aac837f5f54cf32333fed25222d006f287355ec8699a9",
    ),
    "kaggle_web_traffic_weekly": (
        "https://zenodo.org/records/4656664/files/kaggle_web_traffic_weekly_dataset.zip",
        "5d286ff0c9e4485eae74525edec9540ff4b689ec9b580cf9e85c8ab7225d29c1",
    ),
    "solar_10_minutes": (
        "https://zenodo.org/records/4656144/files/solar_10_minutes_dataset.zip",
        "63ec43cefc45d87af17f06255daad8343cc2593d3572e4d7178d791ab9387390",
    ),
    "solar_weekly": (
        "https://zenodo.org/records/4656151/files/solar_weekly_dataset.zip",
        "421426b22c22997697aeeaadb8e71cc73a7a0a36ed8097037ff6b378650f428f",
    ),
    "car_parts": (
        "https://zenodo.org/records/4656022/files/car_parts_dataset_with_missing_values.zip",
        "80557703397c7dca6c007bd28930b0e213e529f428afd02e5af87804fdc38ee1",
    ),
    "fred_md": (
        "https://zenodo.org/records/4654833/files/fred_md_dataset.zip",
        "305c0edd2b5e97159c6339be4990ea97fdf86772c1edef2a0dfc836bf29f45c3",
    ),
    "traffic_hourly": (
        "https://zenodo.org/records/4656132/files/traffic_hourly_dataset.zip",
        "3db12ba866a9c9d3c8109b7b6d189a990c38d0e5002fa2617022157358d08299",
    ),
    "traffic_weekly": (
        "https://zenodo.org/records/4656135/files/traffic_weekly_dataset.zip",
        "df3fc458fb1d6f770451fc45c43b930c091e69e86d508410dae4843918851525",
    ),
    "hospital": (
        "https://zenodo.org/records/4656014/files/hospital_dataset.zip",
        "8fd4085efb4517508e30fc69247eee9b74b300765bc6e94482c5d250efba66e5",
    ),
    "covid_deaths": (
        "https://zenodo.org/records/4656009/files/covid_deaths_dataset.zip",
        "baf11e0982c307f2dae25ff0a6faeb70ac14db8f2dcc71da75ff57563008f1b2",
    ),
    "sunspot": (
        "https://zenodo.org/records/4654773/files/sunspot_dataset_with_missing_values.zip",
        "f83d60e56830b30890d0c938dd87e3446658d5fc2b65164b8b3003d8d52ca19e",
    ),
    "saugeenday": (
        "https://zenodo.org/records/4656058/files/saugeenday_dataset.zip",
        "061cb56ee6829d5686e5e08f1a61f4c0af682e32c37824e79926fc11148747df",
    ),
    "us_births": (
        "https://zenodo.org/records/4656049/files/us_births_dataset.zip",
        "cca9ebce263e6a8cd7c776c002e01ff1f904d8bce5dd2c8103cbed8bc6f8b391",
    ),
    "solar_4_seconds": (
        "https://zenodo.org/records/4656027/files/solar_4_seconds_dataset.zip",
        "9aff580f3cce6b8864572117b2b1cbbf410cc46e9ec40a90201c14bd0296f4fd",
    ),
    "wind_4_seconds": (
        "https://zenodo.org/records/4656032/files/wind_4_seconds_dataset.zip",
        "4214cbf21c1b0f27e4ce06e5ed4fe3b900d49ce81b57c27b1495cf3d81792bca",
    ),
    "rideshare": (
        "https://zenodo.org/records/5122114/files/rideshare_dataset_with_missing_values.zip",
        "5f83feec4970ff306108f50ac3c13f1adddbf96274226bc0b03655dfdab04567",
    ),
    "oikolab_weather": (
        "https://zenodo.org/records/5184708/files/oikolab_weather_dataset.zip",
        "6f0d2dce3a5aa17c26627ea6107cbf4e5b10050f8a1648d6d03306cd0777f735",
    ),
    "temperature_rain": (
        "https://zenodo.org/records/5129073/files/temperature_rain_dataset_with_missing_values.zip",
        "36a8c8cce2a99a8372ff8f82450b50dcc1b5eff653820c7a828d56730fe325fb",
    ),
}


def catalog() -> pl.DataFrame:
    """List dataset identifiers, origins and file checksums.

    Parameters
    ----------
    None

    Returns
    -------
    pl.DataFrame
        Catalogue metadata without downloading any datasets.

    Examples
    --------
    >>> "synthetic" in catalog()["name"]
    True
    """
    rows: list[tuple[str, str, str | None]] = [
        ("synthetic", "generated", None),
        ("air_passengers", "R datasets", None),
    ]
    aliases = {
        "long": "long_horizon",
        "hierarchy": "hierarchical",
        "vn1-forecasting-competition": "vn1",
        "vn2-inventory-competition": "vn2",
    }
    for name, (url, digest) in SOURCES.items():
        rows.append((aliases.get(name, name), url, digest))
    return pl.DataFrame(
        rows, schema={"name": pl.String, "source": pl.String, "sha256": pl.String}, orient="row"
    ).sort("name")
