from typing import List

from pydantic import BaseModel, Field, field_validator, model_validator

EXAMPLE_HOUSE = {
    "area": 1710,
    "bedrooms": 3,
    "bathrooms": 2,
    "age": 15,
    "quality": 7,
    "basement_area": 856,
    "garage_cars": 2,
    "lot_area": 8450,
    "neighborhood": "CollgCr",
}


class HouseFeatures(BaseModel):
    """One house. Field names must match the columns the pipeline was trained on."""

    # Hard limits only catch impossible values. Values outside the *training* range
    # still pass, but come back with a warning (see main.py).
    area:          float = Field(..., gt=200, le=10000, description="Above-ground living area (sq ft)")
    bedrooms:      int   = Field(..., ge=0, le=10, description="Bedrooms above ground")
    bathrooms:     int   = Field(..., ge=0, le=6, description="Full bathrooms")
    age:           int   = Field(..., ge=0, le=150, description="Age of the house in years")
    quality:       int   = Field(..., ge=1, le=10, description="Overall quality, 1 (poor) to 10 (excellent)")
    basement_area: float = Field(..., ge=0, le=10000, description="Total basement area (sq ft), 0 if none")
    garage_cars:   int   = Field(..., ge=0, le=6, description="Garage capacity in cars, 0 if none")
    lot_area:      float = Field(..., ge=500, le=500000, description="Lot size (sq ft)")
    neighborhood:  str   = Field(..., min_length=1, description="Ames neighborhood code, e.g. CollgCr")

    model_config = {"json_schema_extra": {"example": EXAMPLE_HOUSE}}

    @field_validator("neighborhood")
    @classmethod
    def strip_neighborhood(cls, v: str) -> str:
        return v.strip()

    @model_validator(mode="after")
    def check_area_per_bedroom(self):
        # Same idea as the old project: tiny area per bedroom means a fake/invalid listing
        if self.bedrooms > 0:
            area_per_bed = self.area / self.bedrooms
            if area_per_bed < 100:
                raise ValueError(
                    f"Area per bedroom is too small ({area_per_bed:.0f} sq ft). Data seems invalid."
                )
        return self


class BatchHouseFeatures(BaseModel):
    houses: List[HouseFeatures] = Field(..., min_length=1, max_length=500)

    model_config = {"json_schema_extra": {"example": {"houses": [EXAMPLE_HOUSE]}}}